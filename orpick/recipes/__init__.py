"""Audited recipes: 12 strategies resolved to concrete per-family recipes.

Importing this package builds the catalog (registers every concrete recipe).
"""
from .recipe import RECIPES, Recipe, get_recipe
from . import catalog
from .catalog import (STRATEGIES, FRAGILE_STRATEGIES, Strategy, recipes_for, all_recipes,
                      strategy_hit_matrix, ALL_TEMPLATES, set_fragile_enabled, fragile_enabled)

__all__ = ["RECIPES", "Recipe", "get_recipe", "STRATEGIES", "FRAGILE_STRATEGIES", "Strategy",
           "recipes_for", "all_recipes", "strategy_hit_matrix", "ALL_TEMPLATES",
           "set_fragile_enabled", "fragile_enabled"]
