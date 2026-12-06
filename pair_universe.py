"""
Curated universe of economic twin stock & ETF pairs across uncorrelated market sectors.
Includes both the classic household pairs (from academic & practitioner StatArb literature)
and modern liquid institutional sector pairs.
"""

DEFAULT_PAIR_UNIVERSE = [
    # 1. Consumer Staples & Beverages (The classic Coke vs. Pepsi benchmark)
    {"pair_id": "PEP_KO", "ticker_a": "PEP", "ticker_b": "KO", "sector": "Consumer Staples"},
    {"pair_id": "WMT_TGT", "ticker_a": "WMT", "ticker_b": "TGT", "sector": "Discount Retail"},
    # 2. Home Improvement Retail
    {"pair_id": "HD_LOW", "ticker_a": "HD", "ticker_b": "LOW", "sector": "Home Improvement"},
    # 3. Energy Majors & E&P
    {"pair_id": "XOM_CVX", "ticker_a": "XOM", "ticker_b": "CVX", "sector": "Energy Integrated"},
    {"pair_id": "OXY_COP", "ticker_a": "OXY", "ticker_b": "COP", "sector": "Energy E&P"},
    # 4. Semiconductors & AI Hardware
    {"pair_id": "AMD_NVDA", "ticker_a": "AMD", "ticker_b": "NVDA", "sector": "Semiconductors"},
    {"pair_id": "MU_INTC", "ticker_a": "MU", "ticker_b": "INTC", "sector": "Semiconductors Memory/Logic"},
    {"pair_id": "AMAT_LRCX", "ticker_a": "AMAT", "ticker_b": "LRCX", "sector": "Semiconductor Equipment"},
    # 5. Financials, Mega-Banks & Payment Networks
    {"pair_id": "JPM_BAC", "ticker_a": "JPM", "ticker_b": "BAC", "sector": "Money Center Banks"},
    {"pair_id": "GS_MS", "ticker_a": "GS", "ticker_b": "MS", "sector": "Investment Banking"},
    {"pair_id": "V_MA", "ticker_a": "V", "ticker_b": "MA", "sector": "Payment Networks"},
    # 6. Industrials, Logistics & Aerospace/Defense
    {"pair_id": "UPS_FDX", "ticker_a": "UPS", "ticker_b": "FDX", "sector": "Logistics & Freight"},
    {"pair_id": "LMT_NOC", "ticker_a": "LMT", "ticker_b": "NOC", "sector": "Aerospace & Defense"},
    # 7. Autos & Airlines
    {"pair_id": "F_GM", "ticker_a": "F", "ticker_b": "GM", "sector": "Automakers"},
    {"pair_id": "DAL_UAL", "ticker_a": "DAL", "ticker_b": "UAL", "sector": "Airlines"},
    # 8. Precious Metals & Macro ETFs
    {"pair_id": "GDX_GLD", "ticker_a": "GDX", "ticker_b": "GLD", "sector": "Gold Miners vs Bullion"},
    {"pair_id": "SLV_GLD", "ticker_a": "SLV", "ticker_b": "GLD", "sector": "Silver vs Gold"},
    # 9. Apparel (Included to test Cointegration Breakdown Protection on structural diverges)
    {"pair_id": "NKE_UAA", "ticker_a": "NKE", "ticker_b": "UAA", "sector": "Footwear & Apparel"},
]


def get_unique_tickers(pairs=None):
    """Returns a sorted list of unique ticker symbols across all configured pairs."""
    target_pairs = pairs if pairs is not None else DEFAULT_PAIR_UNIVERSE
    tickers = set()
    for p in target_pairs:
        tickers.add(p["ticker_a"])
        tickers.add(p["ticker_b"])
    return sorted(tickers)


def get_pair_by_id(pair_id, pairs=None):
    """Looks up a pair configuration dictionary by its pair_id (e.g. 'PEP_KO')."""
    target_pairs = pairs if pairs is not None else DEFAULT_PAIR_UNIVERSE
    for p in target_pairs:
        if p["pair_id"] == pair_id:
            return p
    return None
