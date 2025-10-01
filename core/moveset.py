# core/moveset.py
from dataclasses import dataclass
from enum import Enum, auto
from typing import Dict, Any, List, Optional

class ActionID(Enum):
    IDLE = auto()
    WALK_LEFT = auto()
    WALK_RIGHT = auto()
    SHORT_JUMP = auto()
    LONG_JUMP = auto()
    ATTACK = auto()
    JUMP_ATTACK = auto()
    DASH = auto()
    DROP_DOWN = auto()

@dataclass
class ActionSpec:
    name: str
    keys: List[str]
    hold_ms: int
    cooldown_ms: int = 50
    constraints: Optional[Dict[str, Any]] = None
    weight: float = 1.0

DEFAULT_ACTIONS: Dict[ActionID, ActionSpec] = {
    ActionID.IDLE:        ActionSpec("IDLE", [], 0),
    ActionID.WALK_LEFT:   ActionSpec("WALK_LEFT", ["LEFT"], 120),
    ActionID.WALK_RIGHT:  ActionSpec("WALK_RIGHT", ["RIGHT"], 120),
    ActionID.SHORT_JUMP:  ActionSpec("SHORT_JUMP", ["JUMP"], 60, constraints={"can_jump": True}),
    ActionID.LONG_JUMP:   ActionSpec("LONG_JUMP", ["JUMP"], 220, constraints={"can_jump": True}),
    ActionID.ATTACK:      ActionSpec("ATTACK", ["ATTACK"], 40, cooldown_ms=150),
    ActionID.JUMP_ATTACK: ActionSpec("JUMP_ATTACK", ["JUMP","ATTACK"], 120, constraints={"can_jump": True}),
    ActionID.DASH:        ActionSpec("DASH", ["DASH"], 50, cooldown_ms=300, constraints={"can_dash": True}),
    ActionID.DROP_DOWN:   ActionSpec("DROP_DOWN", ["DOWN","JUMP"], 50),
}

class Moveset:
    def __init__(self, actions: Dict[ActionID, ActionSpec] = None):
        self.actions = actions or DEFAULT_ACTIONS

    def list_actions(self) -> List[ActionID]:
        return list(self.actions.keys())

    def to_low_level(self, action_id: ActionID) -> ActionSpec:
        return self.actions[action_id]
