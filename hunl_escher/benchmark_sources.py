"""Immutable production identities and fixed external benchmark budgets."""
from .continuation_sources import source_profile


def benchmark_profile(hours=128):
    if hours == 368:
        # Inference-only identity; adding a benchmark does not enable continuation.
        return dict(hours=368, label='P368', iteration=17331, seed=20261115,
            uri='gs://clever-overview-399515-fhp-escher-results/hunl/hunl-p296-plus72-batch-20261201',
            policy_sha256='7558dab48c6918b4b6d6acad29ae41069ffa9a3f8219468afb8f3d26183d7d98',
            manifest_sha256='541ad06ffbe334761c9bc8f808f9030c2a16f2a09b807fddaf0fbaffd0add8b4',
            counts={'slumbot': (0, 8000)})
    if hours == 128:
        manifest = 'a08210f79bcddebc564109886673d38cb7c8002326b682b2b66f085eb54c048b'
        counts = {'slumbot': (0, 20000), 'gtow': (0, 8000)}
    elif hours == 200:
        manifest = '55b08d9fe715a671e5bf30576bcb87a22a7ef67e9fcf32861778a90647ec81b2'
        # User-selected sample cap, not a claim about a provider's daily quota.
        counts = {'slumbot': (0, 8000)}
    else:
        raise ValueError('External benchmark policy must be P128, P200 or P368')
    return dict(source_profile(hours), label=f'P{hours}', manifest_sha256=manifest,
                counts=counts)
