"""Sensor and room position data for the home layout."""

from src.config import WALL_PADDING, DOOR_HEIGHT, TABLE_WIDTH


def get_rooms():
    """Get room definitions for the floor plan."""
    return [
        {"name": "", "top": 0, "left": 0, "width": 700, "height": 500},
        {
            "name": "Kitchen",
            "top": 0,
            "left": 0,
            "width": 250 - WALL_PADDING,
            "height": 150 - WALL_PADDING,
        },
        {
            "name": "Dining",
            "top": 150,
            "left": 0,
            "width": 250 - WALL_PADDING,
            "height": 150,
        },
        {
            "name": "Living",
            "top": 300,
            "left": 0,
            "width": 250 - WALL_PADDING,
            "height": 200,
        },
        {
            "name": "Bathroom",
            "top": 0,
            "left": 250,
            "width": 150 - WALL_PADDING,
            "height": 150 - WALL_PADDING,
        },
        {
            "name": "Main Hall",
            "top": 150,
            "left": 250 - WALL_PADDING,
            "width": 100,
            "height": 350,
        },
        {
            "name": "",
            "top": 0,
            "left": 400 - WALL_PADDING,
            "width": 100 + WALL_PADDING,
            "height": 250 - WALL_PADDING,
        },
        {
            "name": "",
            "top": 150,
            "left": 350 - WALL_PADDING,
            "width": 50,
            "height": 100 - WALL_PADDING,
        },
        {
            "name": "Office",
            "top": 0,
            "left": 500,
            "width": 275,
            "height": 150 - WALL_PADDING,
        },
        {
            "name": "Bedroom",
            "top": 150,
            "left": 500,
            "width": 275,
            "height": 100 - WALL_PADDING,
        },
        {"name": "Bedroom", "top": 250, "left": 350, "width": 200, "height": 250},
        {
            "name": "Bathroom",
            "top": 250,
            "left": 550,
            "width": 150,
            "height": 125 - WALL_PADDING,
        },
        {"name": "Closet", "top": 375, "left": 550, "width": 150, "height": 125},
    ]


def get_doors():
    """Get door sensor positions."""
    return [
        {
            "name": "D001",
            "top": 500 - DOOR_HEIGHT,
            "left": 250 - WALL_PADDING,
            "width": 100,
            "height": DOOR_HEIGHT,
        },
        {
            "name": "D002",
            "top": 0,
            "left": 130 - WALL_PADDING,
            "width": 100,
            "height": DOOR_HEIGHT,
        },
        {
            "name": "D003",
            "top": 150 - DOOR_HEIGHT,
            "left": 250 - WALL_PADDING,
            "width": 100,
            "height": DOOR_HEIGHT,
        },
        {
            "name": "D004",
            "top": 0,
            "left": 400 - WALL_PADDING,
            "width": 100,
            "height": DOOR_HEIGHT,
        },
    ]


def get_temperature_sensors():
    """Get temperature sensor positions."""
    return [
        {
            "name": "T001",
            "top": 350,
            "left": 380,
            "width": TABLE_WIDTH,
            "height": DOOR_HEIGHT,
        },
        {
            "name": "T002",
            "top": 450,
            "left": 20,
            "width": TABLE_WIDTH,
            "height": DOOR_HEIGHT,
        },
        {
            "name": "T003",
            "top": 110,
            "left": 20,
            "width": TABLE_WIDTH,
            "height": DOOR_HEIGHT,
        },
        {
            "name": "T004",
            "top": 175,
            "left": 258,
            "width": TABLE_WIDTH,
            "height": DOOR_HEIGHT,
        },
        {
            "name": "T005",
            "top": 65,
            "left": 610,
            "width": TABLE_WIDTH,
            "height": DOOR_HEIGHT,
        },
    ]


def get_motion_sensors():
    """Get motion sensor positions."""
    return [
        {"name": "M001", "top": 450, "left": 500},
        {"name": "M002", "top": 450, "left": 380},
        {"name": "M003", "top": 390, "left": 380},
        {"name": "M004", "top": 280, "left": 530},
        {"name": "M005", "top": 280, "left": 440},
        {"name": "M006", "top": 280, "left": 360},
        {"name": "M007", "top": 330, "left": 430, "area": "large"},
        {"name": "M008", "top": 280, "left": 320},
        {"name": "M009", "top": 300, "left": 220},
        {"name": "M010", "top": 370, "left": 220},
        {"name": "M011", "top": 430, "left": 290},
        {"name": "M012", "top": 380, "left": 120},
        {"name": "M013", "top": 280, "left": 120},
        {"name": "M014", "top": 170, "left": 120},
        {"name": "M015", "top": 70, "left": 60},
        {"name": "M016", "top": 30, "left": 160},
        {"name": "M017", "top": 70, "left": 160},
        {"name": "M018", "top": 140, "left": 200},
        {"name": "M019", "top": 40, "left": 70, "area": "large"},
        {"name": "M020", "top": 280, "left": 120, "area": "large"},
        {"name": "M021", "top": 210, "left": 280},
        {"name": "M022", "top": 190, "left": 380},
        {"name": "M023", "top": 170, "left": 450},
        {"name": "M024", "top": 150, "left": 550, "area": "large"},
        {"name": "M025", "top": 100, "left": 650},
        {"name": "M026", "top": 20, "left": 590},
        {"name": "M027", "top": 30, "left": 520, "area": "large"},
        {"name": "M028", "top": 100, "left": 450},
        {"name": "M029", "top": 50, "left": 370},
        {"name": "M030", "top": 30, "left": 420},
        {"name": "M031", "top": 80, "left": 280},
    ]


def get_rooms_for_3d():
    """Get room definitions optimized for 3D visualization (only named rooms)."""
    return [
        {"name": "Kitchen", "left": 0, "top": 0, "width": 250 - WALL_PADDING, "height": 150 - WALL_PADDING, "color": "rgb(135, 206, 250)"},  # Sky blue
        {"name": "Dining", "left": 0, "top": 150, "width": 250 - WALL_PADDING, "height": 150, "color": "rgb(144, 238, 144)"},  # Light green
        {"name": "Living", "left": 0, "top": 300, "width": 250 - WALL_PADDING, "height": 200, "color": "rgb(255, 255, 153)"},  # Light yellow
        {"name": "Bathroom", "left": 250, "top": 0, "width": 150 - WALL_PADDING, "height": 150 - WALL_PADDING, "color": "rgb(224, 255, 255)"},  # Light cyan
        {"name": "Main Hall", "left": 250 - WALL_PADDING, "top": 150, "width": 100, "height": 350, "color": "rgb(245, 222, 179)"},  # Wheat
        {"name": "Office", "left": 500, "top": 0, "width": 275, "height": 150 - WALL_PADDING, "color": "rgb(230, 230, 250)"},  # Lavender
        {"name": "Bedroom", "left": 500, "top": 150, "width": 275, "height": 100 - WALL_PADDING, "color": "rgb(255, 182, 193)"},  # Light pink
        {"name": "Bedroom", "left": 350, "top": 250, "width": 200, "height": 250, "color": "rgb(255, 218, 185)"},  # Peach puff
        {"name": "Bathroom", "left": 550, "top": 250, "width": 150, "height": 125 - WALL_PADDING, "color": "rgb(224, 255, 255)"},  # Light cyan
        {"name": "Closet", "left": 550, "top": 375, "width": 150, "height": 125, "color": "rgb(211, 211, 211)"},  # Light gray
    ]
