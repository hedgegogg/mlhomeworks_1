import torch


class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, signal, strength):
        ctx.strength = strength
        return signal.view_as(signal)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.strength * grad_output, None


class GradientReversalLayer(torch.nn.Module):
    def __init__(self, strength=1.0):
        super().__init__()
        self.strength = float(strength)

    def forward(self, signal):
        return GradientReversalFunction.apply(signal, self.strength)


class GAN(torch.nn.Module):
    def __init__(self, channels, gradient_reversal_strength=1.0,
                 activation=lambda: torch.nn.LeakyReLU(negative_slope=0.5)):
        super().__init__()
        self.generator_discriminator_bridge = GradientReversalLayer(gradient_reversal_strength)
        self.gradient_reversal = self.generator_discriminator_bridge
        generator_layers = []
        for i in range(len(channels) - 1):
            generator_layers.append(torch.nn.Linear(channels[i], channels[i + 1]))
            if i < len(channels) - 2:
                generator_layers.append(activation())
        generator_layers.append(torch.nn.Tanh())
        self.generator = torch.nn.Sequential(*generator_layers)

        discriminator_layers = []
        reversed_channels = list(reversed(channels))
        for i in range(len(reversed_channels) - 1):
            discriminator_layers.append(torch.nn.Linear(reversed_channels[i], reversed_channels[i + 1]))
            if i < len(reversed_channels) - 2:
                discriminator_layers.append(activation())
        self.discriminator = torch.nn.Sequential(*discriminator_layers)
        self.classifier = torch.nn.Linear(channels[0], 1)

    def discriminate(self, signal):
        signal = signal.reshape(signal.shape[0], -1)
        return self.classifier(self.discriminator(signal)).flatten()

    def forward(self, batch):
        generated = self.generator(batch['data']['noise'])
        signal = self.generator_discriminator_bridge(generated)
        real = batch['data'].get('real', batch['data'].get('image'))
        if real is not None:
            real = real.reshape(real.shape[0], -1)
            signal = torch.cat([signal, real], dim=0)
        logits = self.discriminate(signal)
        n_fake = generated.shape[0]
        fake_logits = logits[:n_fake]
        batch['signals'] = {
            'generated': generated,
            'discriminator_logits': logits,
            'discriminator_scores': logits,
            'fake_logits': fake_logits,
            'fake_scores': fake_logits,
        }
        batch['postprocessed'] = {
            'discriminator_score': logits,
            'discriminator_probability': torch.sigmoid(logits),
            'fake_score': fake_logits,
            'fake_probability': torch.sigmoid(fake_logits),
        }
        if real is not None:
            real_logits = logits[n_fake:]
            batch['signals']['real_logits'] = real_logits
            batch['signals']['real_scores'] = real_logits
            batch['postprocessed']['real_score'] = real_logits
            batch['postprocessed']['real_probability'] = torch.sigmoid(real_logits)
        return batch
