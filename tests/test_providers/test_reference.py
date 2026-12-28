"""Tests that the reference covers what the providers export."""

import conductor_providers
from conductor_providers import fastapi, testing

from tests.test_core.reference import members_not_in_the_reference


def test_the_reference_names_every_public_member_of_a_providers_class() -> None:
    assert members_not_in_the_reference([conductor_providers, fastapi, testing]) == set()
