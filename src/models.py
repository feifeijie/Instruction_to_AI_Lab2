"""Two stylization algorithms. See README for papers, models and provenance."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.vgg import make_layers, cfgs


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        block = []
        for i in range(2):
            block += [nn.ReflectionPad2d(1), nn.Conv2d(256, 256, 3),
                      nn.InstanceNorm2d(256)]
            if i == 0:
                block.append(nn.ReLU())
        self.conv_block = nn.Sequential(*block)

    def forward(self, x):
        return x + self.conv_block(x)


def load_generator(path):
    """ResNet-9, compatible with the authors' style_* checkpoints."""
    layers = [nn.ReflectionPad2d(3), nn.Conv2d(3, 64, 7), nn.InstanceNorm2d(64), nn.ReLU()]
    for c in (64, 128):
        layers.extend([nn.Conv2d(c, c*2, 3, 2, 1), nn.InstanceNorm2d(c*2), nn.ReLU()])
    layers.extend(Residual() for _ in range(9))
    for c in (256, 128):
        layers.extend([nn.ConvTranspose2d(c, c//2, 3, 2, 1, output_padding=1),
                       nn.InstanceNorm2d(c//2), nn.ReLU()])
    layers.extend([nn.ReflectionPad2d(3), nn.Conv2d(64, 3, 7), nn.Tanh()])
    net = nn.Sequential(*layers)
    state = torch.load(path, map_location='cpu', weights_only=True)
    # Current InstanceNorm uses per-image statistics. Ignore legacy buffers only.
    net.load_state_dict({k.removeprefix('model.'): v for k, v in state.items()
                         if not k.endswith(('running_mean', 'running_var', 'num_batches_tracked'))},
                        strict=True)
    return net.eval().requires_grad_(False)


def gram(x):
    features = x.flatten(2)
    return features @ features.transpose(1, 2) / features.size(2)


def relative_error(a, b):
    return (a-b).square().sum() / (b.square().sum() + 1e-8)


class Features(nn.Module):
    """VGG19 relu1_1 ... relu5_1 for style, relu4_2 for content."""
    def __init__(self, path):
        super().__init__()
        self.features = make_layers(cfgs['E'])[:30]
        state = torch.load(path, map_location='cpu', weights_only=True)
        self.load_state_dict({k: state[k] for k in self.state_dict()})
        self.eval().requires_grad_(False)
        for key, vals in [('mu', [.485, .456, .406]), ('sd', [.229, .224, .225])]:
            self.register_buffer(key, torch.tensor(vals).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x-self.mu) / self.sd
        grams = []
        for i, op in enumerate(self.features):
            x = op(x)
            if i in (1, 6, 11, 20, 29):
                grams.append(gram(x))
            if i == 22:
                content = x
        return content, grams


def gradients(x):
    # Smooth luminance before differencing to avoid locking in fine texture.
    y = .299*x[:, :1] + .587*x[:, 1:2] + .114*x[:, 2:]
    y = F.avg_pool2d(y, 5, 1, 2, count_include_pad=False)
    return torch.cat((y[:, :, 1:, 1:] - y[:, :, 1:, :-1],
                      y[:, :, 1:, 1:] - y[:, :, :-1, 1:]), dim=1)


def optimize(net, photo, style, weight, guard, steps=180):
    """Adam updates pixels only. Intermediates stay on device until after timing."""
    content = net(photo)[0]
    targets = net(style)[1]
    g = gradients(photo)
    energy = g.square().sum(1, keepdim=True)
    mask = (energy >= torch.quantile(energy, .90)).float()
    x = photo.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([x], lr=.025)
    history, snapshots = [], {}
    for i in range(steps+1):
        optimizer.zero_grad(set_to_none=True)
        c, grams = net(x)
        lc = relative_error(c, content)
        ls = torch.stack([relative_error(a, b) for a,b in zip(grams, targets)]).mean()
        edge = relative_error(gradients(x)*mask, g*mask)
        tv = x.diff(dim=-1).abs().mean() + x.diff(dim=-2).abs().mean()
        loss = lc + weight*ls + .2*tv + guard*edge
        if i in (0, 1, 5, 10, 30, 90, steps) or i % 15 == 0:
            history.append(torch.stack([lc, ls, tv, edge, loss]).detach())
            snapshots[i] = x.detach().clone()
        if i < steps:
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                x.clamp_(0, 1)
    return snapshots, torch.stack(history)
