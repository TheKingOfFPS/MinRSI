"""Resource envelope sealed into both halves of a release."""
from dataclasses import asdict,dataclass
import json
from pathlib import Path

@dataclass(frozen=True)
class Profile:
    slots:int
    active:int
    spares:int

    def __post_init__(self):
        if (any(type(v) is not int for v in asdict(self).values()) or self.slots not in (4,8,12,16)
                or not 1<=self.active<=min(8,self.slots) or not 0<=self.spares<=min(4,self.slots-1)):
            raise ValueError("unsupported executor envelope")

PROFILE=Profile(**json.loads(Path(__import__('os').environ.get('RSI_EXECUTOR_PROFILE', Path(__file__).with_name('executor_profile.json'))).read_text()))
