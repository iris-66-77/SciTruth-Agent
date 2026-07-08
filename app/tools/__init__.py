"""
Tools 模块
"""
from .pubmed import search as pubmed_search
from .wikipedia import search as wikipedia_search
from .local_myth import search as local_myth_search
from .cnki import search as cnki_search, get_urls as cnki_get_urls
from .taste import analyze_style, get_color_scheme, generate_style_suggestion, analyze_taste_profile

__all__ = [
    "pubmed_search",
    "wikipedia_search",
    "local_myth_search",
    "cnki_search",
    "cnki_get_urls",
    "analyze_style",
    "get_color_scheme",
    "generate_style_suggestion",
    "analyze_taste_profile",
]