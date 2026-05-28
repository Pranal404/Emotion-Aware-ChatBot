"""
Shared colors and widget styles for the desktop GUI.

Change journal colors, button colors, or shared button sizing here first. Page
modules should import these dictionaries instead of redefining visual styles.
"""

Theme = {
    "app_bg": "#0B0F17",
    "header_bg": "#AD92B2",
    "page_bg": "#F8EFDf",
    "panel_bg": "#111827",
    "panel_alt": "#1A2333",
    "input_bg": "#161B26",
    "border": "#D7C4A5",
    "ink": "#F3F4F6",
    "muted_ink": "#94A3B8",
    "assistant_bubble": "#1F1630",
    "user_bubble": "#845F96",
    "button": "#6F4E37",
    "button_hover": "#8B5CF6",
    "button_text": "#FFF8EA",
    "calendar_entry": "#A7B89A",
    "calendar_entry_hover": "#8FAF82",
    "calendar_empty": "#4C7C93",
    "calendar_empty_hover": "#E3D1B3",
    "accent": "#7C3AED",
    "start": "#0B0F17",
    "start_hover": "#99C8FF",
    "finish": "#0B0F17",
    "finish_hover": "#B8614C",
    "journal": "#5B6570",
    "journal_hover": "#6FA26B",
    "ready_green": "#36ff6f",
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
    "corner_radius": 10,
    "border_width": 1,
    "border_color": Theme["border"],
    "font": ("Verdana", 18, "bold"),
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
    "hover_color": Theme["border"],
    "text_color": Theme["ink"],
    "corner_radius": 10,
}

QuietButtonStyle = {
    "fg_color": Theme["calendar_empty"],
    "hover_color": Theme["calendar_empty_hover"],
    "text_color": Theme["ink"],
    "corner_radius": 10,
}

# Theme = {
#     "app_bg": "#F3EBDD",
#     "header_bg": "#6F4E37",
#     "page_bg": "#F8EFDf",
#     "panel_bg": "#FFF8EA",
#     "panel_alt": "#F1E3CC",
#     "input_bg": "#FFFDF6",
#     "border": "#D7C4A5",
#     "ink": "#2F2A24",
#     "muted_ink": "#6F6256",
#     "assistant_bubble": "#DED0B6",
#     "user_bubble": "#8FAF9B",
#     "button": "#6F4E37",
#     "button_hover": "#8A6348",
#     "button_text": "#FFF8EA",
#     "calendar_entry": "#A7B89A",
#     "calendar_entry_hover": "#8FAF82",
#     "calendar_empty": "#EFE0C5",
#     "calendar_empty_hover": "#E3D1B3",
#     "accent": "#B7795B",
#     "start": "#6F4E37",
#     "start_hover": "#7F9A73",
#     "finish": "#7A4E42",
#     "finish_hover": "#B8614C",
#     "journal": "#5B6570",
#     "journal_hover": "#6F8791",
#     "ready_green": "#36ff6f",
# }
#
# HeaderButtonSize = {"width": 128, "height": 34}
#
# PrimaryButtonStyle = {
#     "fg_color": Theme["button"],
#     "hover_color": Theme["button_hover"],
#     "text_color": Theme["button_text"],
#     "corner_radius": 10,
# }
#
# HeaderButtonStyle = {
#     "text_color": Theme["button_text"],
#     "corner_radius": 10,
#     "border_width": 1,
#     "border_color": Theme["border"],
#     "font": ("Verdana", 18, "bold"),
# }
#
# StartButtonStyle = {
#     **HeaderButtonStyle,
#     "fg_color": Theme["start"],
#     "hover_color": Theme["start_hover"],
# }
#
# FinishButtonStyle = {
#     **HeaderButtonStyle,
#     "fg_color": Theme["finish"],
#     "hover_color": Theme["finish_hover"],
# }
#
# JournalButtonStyle = {
#     **HeaderButtonStyle,
#     "fg_color": Theme["journal"],
#     "hover_color": Theme["journal_hover"],
# }
#
# SecondaryButtonStyle = {
#     "fg_color": Theme["panel_alt"],
#     "hover_color": Theme["border"],
#     "text_color": Theme["ink"],
#     "corner_radius": 10,
# }
#
# QuietButtonStyle = {
#     "fg_color": Theme["calendar_empty"],
#     "hover_color": Theme["calendar_empty_hover"],
#     "text_color": Theme["ink"],
#     "corner_radius": 10,
# }
