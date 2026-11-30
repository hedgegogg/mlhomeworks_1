import torch
import torch.nn.functional as F


class BinaryIndexTree:
    def __init__(self, vocab_size):
        self.vocab_size = int(vocab_size)
        if self.vocab_size <= 0:
            raise ValueError('vocab_size must be positive')
        self.depth = max(1, (self.vocab_size - 1).bit_length())
        self.max_path_length = self.depth
        self.num_internal_nodes = 2 ** self.depth - 1

    def targets_for_index(self, word_index):
        word_index = int(word_index)
        if word_index < 0 or word_index >= self.vocab_size:
            raise ValueError(f'word index {word_index} is outside vocabulary')
        return format(word_index, f'0{self.depth}b')

    @staticmethod
    def node_id_from_prefix(prefix_bits):
        if isinstance(prefix_bits, str):
            prefix = prefix_bits
        else:
            prefix = ''.join(str(int(bit)) for bit in prefix_bits)
        if not prefix:
            return 0
        depth = len(prefix)
        return (2 ** depth - 1) + int(prefix, 2)

    def path_and_targets(self, word_index):
        targets_string = self.targets_for_index(word_index)
        path = [
            self.node_id_from_prefix(targets_string[:step])
            for step in range(self.depth)
        ]
        targets = [int(bit) for bit in targets_string]
        return path, targets

    def __call__(self, context_word):
        device = context_word.device
        indices = context_word.detach().cpu().reshape(-1).tolist()
        paths = []
        targets = []
        for index in indices:
            path, bits = self.path_and_targets(index)
            paths.append(path)
            targets.append(bits)
        shape = (len(indices), self.max_path_length)
        return {
            'path': torch.tensor(paths, dtype=torch.long, device=device).reshape(shape),
            'targets': torch.tensor(targets, dtype=torch.float32, device=device).reshape(shape),
            'mask': torch.ones(shape, dtype=torch.float32, device=device),
        }


class HierarchicalSoftmax(torch.nn.Module):
    def __init__(self, embedding_dim, vocab_size):
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.targets = BinaryIndexTree(vocab_size)
        # Initial setup supplied by the exercise.
        self.decoder = torch.nn.Embedding(self.targets.num_internal_nodes, self.embedding_dim)
        torch.nn.init.zeros_(self.decoder.weight)

        self.decoder = torch.nn.Embedding(self.targets.num_internal_nodes, self.embedding_dim)
        torch.nn.init.normal_(self.decoder.weight, mean=0.0, std=0.02)

    @property
    def num_internal_nodes(self):
        return self.targets.num_internal_nodes

    @property
    def max_path_length(self):
        return self.targets.max_path_length

    def forward(self, embedding, target_word):
        target_tensors = self.targets(target_word)
        node_vectors = self.decoder(target_tensors['path'])
        logits = torch.einsum('bd,bld->bl', embedding, node_vectors)
        probabilities = torch.sigmoid(logits)
        target_probabilities = torch.where(
            target_tensors['targets'].bool(), probabilities, 1 - probabilities
        )
        per_node_loss = F.binary_cross_entropy_with_logits(
            logits, target_tensors['targets'], reduction='none'
        )
        per_word_loss = (per_node_loss * target_tensors['mask']).sum(dim=1)
        return {
            **target_tensors,
            'logits': logits,
            'probabilities': probabilities,
            'target_probabilities': target_probabilities,
            'total_probability': target_probabilities.prod(dim=1),
            'per_node_loss': per_node_loss,
            'per_word_loss': per_word_loss,
            'loss': per_word_loss.mean(),
        }


class Word2Vec(torch.nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.embedding_dim = int(embedding_dim)
        # Preserve the exercise's initial setup and its random-number order.
        self.encoder = torch.nn.Embedding(self.vocab_size, self.embedding_dim)
        torch.nn.init.zeros_(self.encoder.weight)
        self.hierarchical_softmax = HierarchicalSoftmax(self.embedding_dim, self.vocab_size)
        self.decoder = self.hierarchical_softmax.decoder
        self.num_internal_nodes = self.hierarchical_softmax.num_internal_nodes

        self.encoder = torch.nn.Embedding(self.vocab_size, self.embedding_dim)
        self.hierarchical_softmax = HierarchicalSoftmax(self.embedding_dim, self.vocab_size)
        self.decoder = self.hierarchical_softmax.decoder
        self.num_internal_nodes = self.hierarchical_softmax.num_internal_nodes
        torch.nn.init.normal_(self.encoder.weight, mean=0.0, std=0.02)

    def forward(self, batch):
        embedding = self.encoder(batch['data']['center_word'])
        batch['signals'] = {'embedding': embedding}
        batch['postprocessed'] = {}
        if 'context_word' in batch['data']:
            output = self.hierarchical_softmax(embedding, batch['data']['context_word'])
            for key in ('path', 'targets', 'mask'):
                batch['data'][key] = output[key]
            for key in ('logits', 'probabilities', 'target_probabilities', 'total_probability', 'loss'):
                batch['signals'][key] = output[key]
            batch['postprocessed']['targets'] = (output['probabilities'] >= 0.5).long()
        return batch
