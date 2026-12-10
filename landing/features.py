"""State conditioning for learning small attitude/speed corrections."""
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class DescentFeatures(BaseFeaturesExtractor):
    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=23)
        self.register_buffer("scale", torch.tensor(
            [.2,.2,.2, 1,1,1, 10,10,1, 10,10,10, 1,1,1, 1,1,1,1, 1, 1,1,1], dtype=torch.float32))

    def forward(self, observations):
        return observations*self.scale


def condition_policy(model):
    policy = model.policy
    if isinstance(policy.features_extractor, DescentFeatures): return
    extractor = DescentFeatures(model.observation_space).to(model.device)
    # Preserve the existing function exactly while changing input coordinates.
    with torch.no_grad():
        for network in (policy.mlp_extractor.policy_net, policy.mlp_extractor.value_net):
            network[0].weight.div_(extractor.scale)
    policy.features_extractor = extractor
    policy.pi_features_extractor = extractor
    policy.vf_features_extractor = extractor
    policy.features_extractor_class = DescentFeatures
    model.policy_kwargs["features_extractor_class"] = DescentFeatures
    policy.optimizer.state.clear()
