import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class DINOHead(nn.Module):
    def __init__(self, in_dim, out_dim, use_bn=False, norm_last_layer=True, 
                 nlayers=3, hidden_dim=2048, bottleneck_dim=256):
        super().__init__()
        nlayers = max(nlayers, 1)
        if nlayers == 1:
            self.mlp = nn.Linear(in_dim, bottleneck_dim)
        elif nlayers != 0:
            layers = [nn.Linear(in_dim, hidden_dim)]
            if use_bn:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.GELU())
            for _ in range(nlayers - 2):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                if use_bn:
                    layers.append(nn.BatchNorm1d(hidden_dim))
                layers.append(nn.GELU())
            layers.append(nn.Linear(hidden_dim, bottleneck_dim))
            self.mlp = nn.Sequential(*layers)
        self.apply(self._init_weights)
        self.last_layer = nn.utils.weight_norm(nn.Linear(in_dim, out_dim, bias=False))
        self.last_layer.weight_g.data.fill_(1)
        if norm_last_layer:
            self.last_layer.weight_g.requires_grad = False

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x_proj = self.mlp(x)
        x = nn.functional.normalize(x, dim=-1, p=2)
        logits = self.last_layer(x)
        return x_proj, logits


class ProbDINOHead(nn.Module):
    def __init__(self, in_dim, out_dim, use_bn=False, norm_last_layer=True,
                 nlayers=3, hidden_dim=2048, bottleneck_dim=256, sigma_eps=1e-6):
        super().__init__()
        self.base_head = DINOHead(
            in_dim=in_dim,
            out_dim=out_dim,
            use_bn=use_bn,
            norm_last_layer=norm_last_layer,
            nlayers=nlayers,
            hidden_dim=hidden_dim,
            bottleneck_dim=bottleneck_dim,
        )
        self.var_head = nn.Linear(bottleneck_dim, bottleneck_dim)
        self.softplus = nn.Softplus()
        self.sigma_eps = sigma_eps
        self._init_weights(self.var_head)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        mu, logits = self.base_head(x)
        sigma = self.softplus(self.var_head(mu)) + self.sigma_eps
        return mu, sigma, logits


class RPCHead(nn.Module):
    def __init__(self, in_dim, num_classes, hidden_dim=2048, bottleneck_dim=256):
        super().__init__()
        self.projector = DINOHead(
            in_dim=in_dim,
            out_dim=num_classes,
            nlayers=3,
            hidden_dim=hidden_dim,
            bottleneck_dim=bottleneck_dim,
        )
        self.ova = nn.Linear(bottleneck_dim, num_classes)

    def forward(self, x):
        raw_feature = F.normalize(x, dim=-1)
        embedding, logits = self.projector(x)
        ova_logits = self.ova(embedding)
        return raw_feature, embedding, logits, ova_logits


class ContrastiveLearningViewGenerator(object):
    """Take two random crops of one image as the query and key."""

    def __init__(self, base_transform, n_views=2):
        self.base_transform = base_transform
        self.n_views = n_views

    def __call__(self, x):
        if not isinstance(self.base_transform, list):
            return [self.base_transform(x) for i in range(self.n_views)]
        else:
            return [self.base_transform[i](x) for i in range(self.n_views)]

class SupConLoss(torch.nn.Module):
    """Supervised Contrastive Learning: https://arxiv.org/pdf/2004.11362.pdf.
    It also supports the unsupervised contrastive loss in SimCLR
    From: https://github.com/HobbitLong/SupContrast"""
    def __init__(self, temperature=0.07, contrast_mode='all',
                 base_temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature

    def forward(self, features, labels=None, mask=None):
        """Compute loss for model. If both `labels` and `mask` are None,
        it degenerates to SimCLR unsupervised loss:
        https://arxiv.org/pdf/2002.05709.pdf
        Args:
            features: hidden vector of shape [bsz, n_views, ...].
            labels: ground truth of shape [bsz].
            mask: contrastive mask of shape [bsz, bsz], mask_{i,j}=1 if sample j
                has the same class as sample i. Can be asymmetric.
        Returns:
            A loss scalar.
        """

        device = (torch.device('cuda')
                  if features.is_cuda
                  else torch.device('cpu'))

        if len(features.shape) < 3:
            raise ValueError('`features` needs to be [bsz, n_views, ...],'
                             'at least 3 dimensions are required')
        if len(features.shape) > 3:
            features = features.view(features.shape[0], features.shape[1], -1)

        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError('Cannot define both `labels` and `mask`')
        elif labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == 'one':
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError('Unknown mode: {}'.format(self.contrast_mode))

        # compute logits
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature)

        # for numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # tile mask
        mask = mask.repeat(anchor_count, contrast_count)
        # mask-out self-contrast cases
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask

        # compute log_prob
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

        # compute mean of log-likelihood over positive
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)

        # loss
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()

        return loss



def rpc_ova_scores(ova_logits, num_labeled_classes):
    known_scores = torch.sigmoid(ova_logits[..., :num_labeled_classes])
    return known_scores.max(dim=-1).values.clamp(0.0, 1.0)


def rpc_embedding_fusion(embeddings, old_weights, alpha, anchors=None):
    if embeddings.size(0) == 0:
        return embeddings
    if anchors is None:
        previous = torch.roll(embeddings, shifts=1, dims=0)
        previous = previous.clone()
        previous[0] = embeddings[0]
    else:
        if anchors.shape != embeddings.shape:
            raise ValueError('RPC anchors and embeddings must have the same shape')
        previous = anchors
    return embeddings + alpha * old_weights.unsqueeze(1) * (previous - embeddings)


def rpc_alignment_loss(labeled_delta, unlabeled_delta, old_weights, batch_size):
    if batch_size == 0 or unlabeled_delta.size(0) == 0:
        return labeled_delta.new_tensor(0.0)
    if unlabeled_delta.size(0) % batch_size != 0:
        raise ValueError('Unlabelled RPC samples must be grouped per labelled sample')
    num_pairs = unlabeled_delta.size(0) // batch_size
    weights = old_weights.view(batch_size, num_pairs)
    weighted_delta = (weights.unsqueeze(-1) * unlabeled_delta.view(batch_size, num_pairs, -1)).sum(dim=1)
    weighted_delta = weighted_delta / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
    return (labeled_delta - weighted_delta).pow(2).sum(dim=1).mean()


def rpc_relational_loss(features, prototypes, new_weights, temperature):
    if features.size(0) < 2:
        return features.new_tensor(0.0)
    normalized_features = F.normalize(features, dim=-1)
    normalized_prototypes = F.normalize(prototypes, dim=-1)
    relation = normalized_features @ normalized_prototypes.t()
    similarity = normalized_features @ normalized_features.t()
    pair_weight = torch.softmax(similarity / temperature, dim=1)
    pair_weight = pair_weight * new_weights.unsqueeze(1) * new_weights.unsqueeze(0)
    pair_weight.fill_diagonal_(0.0)
    relation_distance = (relation.unsqueeze(1) - relation.unsqueeze(0)).pow(2).sum(dim=-1)
    denominator = pair_weight.sum().clamp_min(1e-6)
    return (pair_weight * relation_distance).sum() / denominator


def rpc_losses(
    labeled_embeddings,
    unlabeled_embeddings,
    labeled_weak_embeddings,
    unlabeled_weak_embeddings,
    unlabeled_ova_logits,
    unlabeled_features,
    classifier_weight,
    num_labeled_classes,
    alpha,
    temperature,
):
    batch_size = labeled_embeddings.size(0)
    old_weights = rpc_ova_scores(unlabeled_ova_logits, num_labeled_classes)
    fused_unlabeled = rpc_embedding_fusion(
        unlabeled_embeddings,
        old_weights,
        alpha,
        anchors=labeled_embeddings,
    )
    labeled_delta = labeled_weak_embeddings - labeled_embeddings
    unlabeled_delta = fused_unlabeled - unlabeled_weak_embeddings
    align_loss = rpc_alignment_loss(labeled_delta, unlabeled_delta, old_weights, batch_size)
    new_loss = rpc_relational_loss(
        unlabeled_features,
        classifier_weight[:num_labeled_classes],
        1.0 - old_weights,
        temperature,
    )
    return align_loss, new_loss, old_weights


def ova_loss(ova_logits, labels, num_labeled_classes, mask_lab):
    if not mask_lab.any():
        return ova_logits.new_tensor(0.0)
    targets = torch.zeros_like(ova_logits[mask_lab])
    labeled_labels = labels[mask_lab].long()
    targets[:, :num_labeled_classes].scatter_(1, labeled_labels.unsqueeze(1), 1.0)
    return F.binary_cross_entropy_with_logits(ova_logits[mask_lab], targets)


def info_nce_logits(features, n_views=2, temperature=1.0, device='cuda'):

    b_ = 0.5 * int(features.size(0))

    labels = torch.cat([torch.arange(b_) for i in range(n_views)], dim=0)
    labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
    labels = labels.to(device)

    features = F.normalize(features, dim=1)

    similarity_matrix = torch.matmul(features, features.T)

    # discard the main diagonal from both: labels and similarities matrix
    mask = torch.eye(labels.shape[0], dtype=torch.bool).to(device)
    labels = labels[~mask].view(labels.shape[0], -1)
    similarity_matrix = similarity_matrix[~mask].view(similarity_matrix.shape[0], -1)

    # select and combine multiple positives
    positives = similarity_matrix[labels.bool()].view(labels.shape[0], -1)

    # select only the negatives the negatives
    negatives = similarity_matrix[~labels.bool()].view(similarity_matrix.shape[0], -1)

    logits = torch.cat([positives, negatives], dim=1)
    labels = torch.zeros(logits.shape[0], dtype=torch.long).to(device)

    logits = logits / temperature
    return logits, labels


def get_params_groups(model):
    regularized = []
    not_regularized = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # we do not regularize biases nor Norm parameters
        if name.endswith(".bias") or len(param.shape) == 1:
            not_regularized.append(param)
        else:
            regularized.append(param)
    return [{'params': regularized}, {'params': not_regularized, 'weight_decay': 0.}]


def _wasserstein_pairwise_logits(mu_a, sigma_a, mu_b, sigma_b, temperature=0.1):
    dist_sq = torch.cdist(mu_a, mu_b, p=2).pow(2) + torch.cdist(sigma_a, sigma_b, p=2).pow(2)
    return -dist_sq / temperature


def wasserstein_unsup_contrastive_loss_v1(mu, sigma, temperature=0.1):
    mu_1, mu_2 = mu.chunk(2)
    sigma_1, sigma_2 = sigma.chunk(2)

    logits = _wasserstein_pairwise_logits(mu_1, sigma_1, mu_2, sigma_2, temperature=temperature)
    labels = torch.arange(mu_1.size(0), device=mu.device)
    return F.cross_entropy(logits, labels)


def wasserstein_unsup_contrastive_loss_v2(mu, sigma, temperature=0.1):
    mu_1, mu_2 = mu.chunk(2)
    sigma_1, sigma_2 = sigma.chunk(2)

    logits_12 = _wasserstein_pairwise_logits(mu_1, sigma_1, mu_2, sigma_2, temperature=temperature)
    logits_21 = _wasserstein_pairwise_logits(mu_2, sigma_2, mu_1, sigma_1, temperature=temperature)
    labels = torch.arange(mu_1.size(0), device=mu.device)
    return 0.5 * (F.cross_entropy(logits_12, labels) + F.cross_entropy(logits_21, labels))


def wasserstein_unsup_contrastive_loss(mu, sigma, temperature=0.1):
    return wasserstein_unsup_contrastive_loss_v1(mu=mu, sigma=sigma, temperature=temperature)


def _masked_sup_contrastive_from_logits(logits, labels, mask_lab):
    bsz = logits.size(0)
    eye_mask = torch.eye(bsz, device=logits.device, dtype=torch.bool)
    logits = logits.masked_fill(eye_mask, float('-inf'))
    log_prob = F.log_softmax(logits, dim=1)

    labeled_indices = torch.where(mask_lab)[0]
    if labeled_indices.numel() <= 1:
        return logits.new_tensor(0.0)

    valid_losses = []
    labels_l = labels[labeled_indices]
    for local_i, idx_i in enumerate(labeled_indices):
        pos_mask = labels_l == labels_l[local_i]
        pos_indices = labeled_indices[pos_mask]
        pos_indices = pos_indices[pos_indices != idx_i]
        if pos_indices.numel() == 0:
            continue
        valid_losses.append(-log_prob[idx_i, pos_indices].mean())

    if len(valid_losses) == 0:
        return logits.new_tensor(0.0)

    return torch.stack(valid_losses).mean()


def wasserstein_sup_contrastive_loss_v1(mu, sigma, labels, mask_lab, temperature=0.1):
    mu_1, mu_2 = mu.chunk(2)
    sigma_1, sigma_2 = sigma.chunk(2)

    logits = _wasserstein_pairwise_logits(mu_1, sigma_1, mu_2, sigma_2, temperature=temperature)
    return _masked_sup_contrastive_from_logits(logits, labels, mask_lab)


def wasserstein_sup_contrastive_loss_v2(mu, sigma, labels, mask_lab, temperature=0.1):
    mu_1, mu_2 = mu.chunk(2)
    sigma_1, sigma_2 = sigma.chunk(2)

    logits_12 = _wasserstein_pairwise_logits(mu_1, sigma_1, mu_2, sigma_2, temperature=temperature)
    logits_21 = _wasserstein_pairwise_logits(mu_2, sigma_2, mu_1, sigma_1, temperature=temperature)

    loss_12 = _masked_sup_contrastive_from_logits(logits_12, labels, mask_lab)
    loss_21 = _masked_sup_contrastive_from_logits(logits_21, labels, mask_lab)
    return 0.5 * (loss_12 + loss_21)


def wasserstein_sup_contrastive_loss(mu, sigma, labels, mask_lab, temperature=0.1):
    return wasserstein_sup_contrastive_loss_v1(mu=mu, sigma=sigma, labels=labels, mask_lab=mask_lab, temperature=temperature)


def distribution_calibration_loss(mu, sigma):
    sigma_sq = sigma.pow(2)
    kl_per_dim = mu.pow(2) + sigma_sq - 1.0 - torch.log(sigma_sq + 1e-12)
    return 0.5 * kl_per_dim.sum(dim=1).mean()


def probabilistic_representation_losses(mu, sigma, labels, mask_lab, args):
    version = getattr(args, 'prl_version', 'v1')
    if version == 'v2':
        wuc_loss = wasserstein_unsup_contrastive_loss_v2(mu=mu, sigma=sigma, temperature=args.wass_temp)
        wsc_loss = wasserstein_sup_contrastive_loss_v2(mu=mu, sigma=sigma, labels=labels, mask_lab=mask_lab, temperature=args.wass_temp)
    else:
        wuc_loss = wasserstein_unsup_contrastive_loss_v1(mu=mu, sigma=sigma, temperature=args.wass_temp)
        wsc_loss = wasserstein_sup_contrastive_loss_v1(mu=mu, sigma=sigma, labels=labels, mask_lab=mask_lab, temperature=args.wass_temp)

    cal_loss = distribution_calibration_loss(mu, sigma)
    return {'wuc': wuc_loss, 'wsc': wsc_loss, 'cal': cal_loss}


class DistillLoss(nn.Module):
    def __init__(self, warmup_teacher_temp_epochs, nepochs, 
                 ncrops=2, warmup_teacher_temp=0.07, teacher_temp=0.04,
                 student_temp=0.1):
        super().__init__()
        self.student_temp = student_temp
        self.ncrops = ncrops
        self.teacher_temp_schedule = np.concatenate((
            np.linspace(warmup_teacher_temp,
                        teacher_temp, warmup_teacher_temp_epochs),
            np.ones(nepochs - warmup_teacher_temp_epochs) * teacher_temp
        ))

    def forward(self, student_output, teacher_output, epoch):
        """
        Cross-entropy between softmax outputs of the teacher and student networks.
        """
        student_out = student_output / self.student_temp
        student_out = student_out.chunk(self.ncrops)

        # teacher centering and sharpening
        temp = self.teacher_temp_schedule[epoch]
        teacher_out = F.softmax(teacher_output / temp, dim=-1)
        teacher_out = teacher_out.detach().chunk(2)

        total_loss = 0
        n_loss_terms = 0
        for iq, q in enumerate(teacher_out):
            for v in range(len(student_out)):
                if v == iq:
                    # we skip cases where student and teacher operate on the same view
                    continue
                loss = torch.sum(-q * F.log_softmax(student_out[v], dim=-1), dim=-1)
                total_loss += loss.mean()
                n_loss_terms += 1
        total_loss /= n_loss_terms
        return total_loss
