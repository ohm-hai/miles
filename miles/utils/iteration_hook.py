"""Optional deployment callback at the native synchronous iteration boundary."""

from functools import partial

from miles.utils.function_registry import load_function


def iteration_end_hook(args):
    selected = args.custom_iteration_end_hook_path
    if selected is None:
        return None
    # Hook configuration is optional; do not import deployment modules when disabled.
    from miles.utils.args.custom_view import compute_custom_function_config

    return partial(load_function(selected.path, sync_required=True), compute_custom_function_config(args, selected))
