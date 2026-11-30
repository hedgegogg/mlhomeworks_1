import torch


class BatchNorm(torch.nn.Module):
    def __init__(self, beta=0.90, eps=1e-4):
        super().__init__()
        self.beta = beta
        self.eps = eps
        self.register_buffer('running_mean', None)
        self.register_buffer('running_var', None)

    def _init_stats(self, signal):
        shape = [1, signal.shape[1]] + [1] * (signal.ndim - 2)
        self.running_mean = torch.zeros(shape, dtype=signal.dtype, device=signal.device)
        self.running_var = torch.ones(shape, dtype=signal.dtype, device=signal.device)

    def _check_stats(self, signal):
        return (self.running_mean is not None
                and self.running_mean.device == signal.device
                and self.running_mean.dtype == signal.dtype
                and self.running_mean.shape == (1, signal.shape[1], *([1] * (signal.ndim - 2))))

    def forward(self, signal):
        if not self._check_stats(signal):
            self._init_stats(signal)
        reduce_dims = [0] + list(range(2, signal.ndim))
        if self.training:
            mean = signal.mean(dim=reduce_dims, keepdim=True)
            variance = ((signal - mean) ** 2).mean(dim=reduce_dims, keepdim=True)
            with torch.no_grad():
                self.running_mean.mul_(self.beta).add_(mean, alpha=1 - self.beta)
                self.running_var.mul_(self.beta).add_(variance, alpha=1 - self.beta)
        else:
            mean = self.running_mean
            variance = self.running_var
        return (signal - mean) / (variance.sqrt() + self.eps)


class Residual(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, signal):
        return signal + self.module(signal)


class Bottleneck(torch.nn.Module):
    def __init__(self, in_channels, prenormalization=torch.nn.Identity,
                 postnormalization=torch.nn.Identity, activation=torch.nn.ReLU,
                 compression=1, **kwargs):
        super().__init__()
        hidden_size = in_channels // compression
        self.block = torch.nn.Sequential(
            prenormalization(),
            torch.nn.Linear(in_channels, hidden_size),
            postnormalization(),
            activation(),
            prenormalization(),
            torch.nn.Linear(hidden_size, in_channels),
            postnormalization(),
        )

    def forward(self, signal):
        return self.block(signal)


class DeepFullyConnectedNet(torch.nn.Module):
    def __init__(self, block=lambda n: torch.nn.Linear(n, n), dim_input=784,
                 dim_embed=128, dim_output=10, n_blocks=3):
        super().__init__()
        # Keep the exercise's initial setup and its random-number sequence.
        self.encoder = torch.nn.Linear(dim_input, dim_output)
        self.blocks = torch.nn.Identity()
        self.decoder = torch.nn.Identity()

        self.encoder = torch.nn.Linear(dim_input, dim_embed)
        self.blocks = torch.nn.Sequential(*[block(dim_embed) for _ in range(n_blocks)])
        self.decoder = torch.nn.Linear(dim_embed, dim_output)

    def __forward_kernel(self, signal):
        signal = signal.reshape(signal.shape[0], -1)
        return self.decoder(self.blocks(self.encoder(signal)))

    def forward(self, batch):
        batch['signals'] = {'output': self.__forward_kernel(batch['data']['image'])}
        self.postprocessing(batch)
        return batch

    def postprocessing(self, batch):
        batch['postprocessed'] = {'class': batch['signals']['output'].argmax(dim=1)}
