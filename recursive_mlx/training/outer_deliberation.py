"""Teacher-force prerecorded reflector/toolcaller text; never run a tool."""

from .outer_distillation import _two_role_objective


def deliberation_objective(models, inner_links, outer_links, pack, *, rounds, latent_steps, nonfinal_loss_weight,
                           recompute):
    return _two_role_objective(
        models["reflector"], models["toolcaller"], inner_links["reflector"],
        inner_links["toolcaller"] if rounds > 1 else None,
        outer_links["outer_rt"], outer_links["outer_tr"] if rounds > 1 else None, pack,
        rounds=rounds, latent_steps=latent_steps, nonfinal_loss_weight=nonfinal_loss_weight, recompute=recompute,
    )
