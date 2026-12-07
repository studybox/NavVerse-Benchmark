import torch
import torch.nn as nn


class SpotInferencePolicy(nn.Module):
    """Standalone inference for the pretrained Spot locomotion policy."""

    def __init__(self, checkpoint_path, device="cuda:0"):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=48,
            hidden_size=512,
            num_layers=1,
        )

        self.actor = nn.Sequential(
            nn.Linear(512, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 12),
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        state = checkpoint["model_state_dict"]

        lstm_state = {
            k.removeprefix("memory_a.rnn."): v
            for k, v in state.items()
            if k.startswith("memory_a.rnn.")
        }

        actor_state = {
            k.removeprefix("actor."): v
            for k, v in state.items()
            if k.startswith("actor.")
        }

        self.lstm.load_state_dict(lstm_state, strict=True)
        self.actor.load_state_dict(actor_state, strict=True)

        self.hidden_states = None

        self.to(device)
        self.eval()
        self.requires_grad_(False)

        print("[COMPAT] Standalone Spot locomotion policy loaded")

    @torch.no_grad()
    def act_inference(self, obs):

        # Compatible with NavVerse observation dictionaries
        # and RSL-RL TensorDict observations.
        if not isinstance(obs, torch.Tensor):
            obs = obs["policy"]

        if obs.ndim != 2 or obs.shape[-1] != 48:
            raise ValueError(
                f"Expected observations [N, 48], got {obs.shape}"
            )

        features, self.hidden_states = self.lstm(
            obs.unsqueeze(0),
            self.hidden_states,
        )

        return self.actor(features.squeeze(0))

    @torch.no_grad()
    def reset(self, dones=None):

        if dones is None:
            self.hidden_states = None
            return

        if self.hidden_states is None:
            return

        h, c = self.hidden_states

        dones = dones.to(
            device=h.device,
            dtype=torch.bool,
        ).reshape(-1)

        h[:, dones, :] = 0.0
        c[:, dones, :] = 0.0
