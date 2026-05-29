"""
Shared colors and widget styles for the desktop GUI.

Change journal colors, button colors, or shared button sizing here first. Page
modules should import these dictionaries instead of redefining visual styles.
"""

Theme = {
    "app_bg": "#101418",
    "header_bg": "#18202A",
    "page_bg": "#111820",
    "panel_bg": "#171E26",
    "panel_alt": "#202A35",
    "input_bg": "#121820",
    "border": "#2E3A45",
    "ink": "#F2F5F7",
    "muted_ink": "#AAB4BF",
    "assistant_bubble": "#222A33",
    "user_bubble": "#2F5F63",
    "button": "#2F6F73",
    "button_hover": "#3A8588",
    "button_text": "#F7FAFA",
    "calendar_entry": "#3E7468",
    "calendar_entry_hover": "#4A897B",
    "calendar_empty": "#1D2730",
    "calendar_empty_hover": "#2A3642",
    "accent": "#4CA7A6",
    "start": "#2F755F",
    "start_hover": "#3C8B70",
    "finish": "#8A4E4A",
    "finish_hover": "#A76059",
    "journal": "#53606A",
    "journal_hover": "#64727E",
    "ready_green": "#5ED18B",
    "warning": "#D89A5B",
}

HeaderButtonSize = {"width": 128, "height": 34}

PrimaryButtonStyle = {
    "fg_color": Theme["button"],
    "hover_color": Theme["button_hover"],
    "text_color": Theme["button_text"],
    "corner_radius": 10,
}

HeaderButtonStyle = {
    "text_color": Theme["button_text"],
    "corner_radius": 8,
    "border_width": 1,
    "border_color": Theme["border"],
    "font": ("Verdana", 14, "bold"),
}

StartButtonStyle = {
    **HeaderButtonStyle,
    "fg_color": Theme["start"],
    "hover_color": Theme["start_hover"],
}

FinishButtonStyle = {
    **HeaderButtonStyle,
    "fg_color": Theme["finish"],
    "hover_color": Theme["finish_hover"],
}

JournalButtonStyle = {
    **HeaderButtonStyle,
    "fg_color": Theme["journal"],
    "hover_color": Theme["journal_hover"],
}

SecondaryButtonStyle = {
    "fg_color": Theme["panel_alt"],
    "hover_color": Theme["calendar_empty_hover"],
    "text_color": Theme["ink"],
    "corner_radius": 8,
}

QuietButtonStyle = {
    "fg_color": Theme["calendar_empty"],
    "hover_color": Theme["calendar_empty_hover"],
    "text_color": Theme["ink"],
    "corner_radius": 8,
}
