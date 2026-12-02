from flax import linen as nn


class CentralizedCritic(nn.Module):
    """
    Centralized value network for MAPPO.

    Input
    -----
    critic_input:
        [batch_size, input_dim]

    Output
    ------
    value:
        [batch_size]
    """

    hidden_dim: int = 256
    second_hidden_dim: int | None = None

    @nn.compact
    def __call__(self, critic_input):
        x = nn.Dense(self.hidden_dim)(critic_input)
        x = nn.tanh(x)

        width = self.hidden_dim if self.second_hidden_dim is None else self.second_hidden_dim
        x = nn.Dense(width)(x)
        x = nn.tanh(x)

        value = nn.Dense(1)(x)

        return value.squeeze(-1)
