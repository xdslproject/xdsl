from xdsl.dialects import get_all_dialects
from xdsl.traits import MemoryEffect, NoMemoryEffect


def test_no_memory_effects_exclusive():
    """
    Make sure that ops that declare NoMemoryEffects don't also have other traits that
    may have memory effects.
    """
    all_dialects = get_all_dialects()

    for dialect_factory in all_dialects.values():
        for op in dialect_factory().operations:
            effects_traits = op.get_traits_of_type(MemoryEffect)
            if effects_traits and op.has_trait(NoMemoryEffect):
                other_traits = tuple(
                    trait
                    for trait in effects_traits
                    if not isinstance(trait, NoMemoryEffect)
                )
                if other_traits:
                    assert not other_traits, op.name
