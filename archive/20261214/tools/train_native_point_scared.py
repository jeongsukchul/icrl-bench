"""Run upstream SafeDarkMujoco with the architecture and Adam in Appendix C."""

import crl2_mujoco
import gin
import torch


class PaperExperiment(crl2_mujoco.Experiment):
    def init_optimizer(self, policy):
        return torch.optim.Adam(policy.trainable_params, lr=self.learning_rate, betas=(0.9, 0.99))


if __name__ == "__main__":
    gin.parse_config("""
        FFTstepEncoder.d_hidden = 64
        FFTstepEncoder.d_output = 64
        TformerTrajEncoder.d_model = 64
        TformerTrajEncoder.n_heads = 8
        TformerTrajEncoder.n_layers = 4
        TformerTrajEncoder.d_ff = 256
        TformerTrajEncoder.dropout_ff = 0.0
        TformerTrajEncoder.dropout_attn = 0.0
        TformerTrajEncoder.dropout_emb = 0.05
        Actor.d_hidden = 64
        NCritics.d_hidden = 64
    """)
    crl2_mujoco.Experiment = PaperExperiment
    crl2_mujoco.main()
