import torch


class Autoencoder(torch.nn.Module):
    def __init__(self, channels, activation=torch.nn.ReLU):
        super().__init__()
        encoder_layers = []
        for i in range(len(channels) - 1):
            encoder_layers.append(torch.nn.Linear(channels[i], channels[i + 1]))
            if i < len(channels) - 2:
                encoder_layers.append(activation())
        self.encoder = torch.nn.Sequential(*encoder_layers)

        decoder_layers = []
        reversed_channels = list(reversed(channels))
        for i in range(len(reversed_channels) - 1):
            decoder_layers.append(torch.nn.Linear(reversed_channels[i], reversed_channels[i + 1]))
            if i < len(reversed_channels) - 2:
                decoder_layers.append(activation())
        self.decoder = torch.nn.Sequential(*decoder_layers)

    def __forward_kernel(self, signal):
        input_shape = signal.shape
        signal = signal.reshape(signal.shape[0], -1)
        signal = self.encoder(signal)
        signal = self.decoder(signal)
        return signal.reshape(input_shape)

    def forward(self, batch):
        reconstruction = self.__forward_kernel(batch['data']['image'])
        batch['signals'] = {'reconstruction': reconstruction}
        return batch
