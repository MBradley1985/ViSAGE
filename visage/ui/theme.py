"""ViSAGE's one look: the Vuetify theme every page uses. Fonts, glass cards
and the rest are in static/sage_theme.css, which every page loads."""

CYAN = "#22d3ee"  # the accent: selected, active, on

VUETIFY_CONFIG = {
    "theme": {
        "defaultTheme": "sage",
        "themes": {
            "sage": {
                "dark": True,
                "colors": {
                    "primary": CYAN,
                    "secondary": "#94a3b8",
                    "background": "#000000",
                    "surface": "#000000",
                    "on-surface": "#ffffff",
                    "on-background": "#ffffff",
                },
            },
        },
    }
}
