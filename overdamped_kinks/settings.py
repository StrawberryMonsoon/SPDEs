"""Edit the main experiment here. Durations are in rescaled physical time."""
from dataclasses import dataclass, replace
from math import isfinite

BETAS = (6.0, 6.5, 7.0)
LENGTH = 10_240.0
DX = 0.4
DT = 0.01
TRACK_DT = 0.1
SIGMA = 1.0
SEED = 1907
BUDGET_GB = 5.0                   # decimal GB, shared by all jobs in one results folder
SIZES = (5_120., LENGTH, 20_480.)
STARTS = ("ordered", "mixed")
# Values are relative half-widths except paired, which is an absolute half-width.
TARGETS = dict(density=.02, D=.05, paired=.02, birth_rate=.05,
               tau_total=.10, tau_paired=.10, tau_survivor=.10)

# Primary run limits in physical units. All windows contain whole blocks.
BLOCK_TIME = 1_000.
MIN_WARM = 20_000.
MAX_WARM = 240_000.
MIN_MEASURE = 80_000.
MAX_MEASURE = 320_000.
CHECK_EVERY = 20_000.             # measurement precision checks
MAX_WINDOW = 80_000.             # per half of the warm-up comparison
TAIL_LIMIT = .2
UNKNOWN_LIMIT = .02              # ancestry diagnostic, unrelated to the 2/3 prediction
LAGS = (1, 2, 4, 8, 16, 32)      # rescaled time, recorded from integer-time origins
PLOT_TIME = 100.
MAX_TRACK_ROWS = 60_000          # per start, first bounded window only
VERSION = 2


def multiple(x, unit):
    n = round(x / unit)
    if n < 1 or abs(n * unit - x) > 1e-8:
        raise ValueError(f"{x} must be a positive whole multiple of {unit}")
    return n


@dataclass(frozen=True)
class Config:
    beta: float = BETAS[0]
    length: float = LENGTH
    dx: float = DX
    dt: float = DT
    track: float = TRACK_DT
    sigma: float = SIGMA
    seed: int = SEED
    block: float = BLOCK_TIME
    min_warm: float = MIN_WARM
    max_warm: float = MAX_WARM
    min_measure: float = MIN_MEASURE
    max_measure: float = MAX_MEASURE
    check_every: float = CHECK_EVERY
    max_window: float = MAX_WINDOW
    demo: bool = False

    @property
    def n(self):
        return multiple(self.length, self.dx)

    @property
    def frames(self):
        return multiple(self.block, self.track)

    @property
    def stride(self):
        return multiple(self.track, self.dt)

    @property
    def name(self):
        return (f"beta{self.beta:g}_L{self.length:g}_dx{self.dx:g}_dt{self.dt:g}"
                f"_track{self.track:g}_sigma{self.sigma:g}_seed{self.seed}")

    def validate(self):
        if not all(isfinite(v) and v > 0 for k, v in vars(self).items()
                   if k not in ('demo', 'seed')):
            raise ValueError("All physical parameters must be positive and finite")
        if self.n < 8 or self.seed < 0 or self.dt*(4 / self.dx**2 + 2) >= 1:
            raise ValueError("Invalid seed, grid or excessive explicit timestep")
        multiple(1., self.track)
        multiple(self.block, 1.)
        multiple(self.track, self.dt)
        for v in (self.min_warm, self.max_warm, self.min_measure, self.max_measure,
                  self.check_every, self.max_window):
            multiple(v, self.block)
        if self.min_warm > self.max_warm or self.min_measure > self.max_measure:
            raise ValueError("Check warm-up and measurement bounds")
        if not self.demo and (multiple(self.min_warm, 2*self.block) < 4
                              or self.max_window < self.min_warm/2
                              or self.block < 2*max(LAGS)):
            raise ValueError("Warm-up or MSD window is too short")
        return self


def demo_config():
    return replace(Config(), length=512., block=40., min_warm=40., max_warm=40.,
                   min_measure=120., max_measure=120., check_every=40.,
                   max_window=40., demo=True)


def jobs(study):
    main = [Config(beta=b) for b in BETAS]
    sizes = [Config(beta=7., length=L) for L in SIZES]
    refine = [Config(), Config(dx=.25), Config(dt=.005)]
    options = dict(main=main, size=sizes, refine=refine, demo=[demo_config()],
                   all=main+sizes)
    return list(dict.fromkeys(c.validate() for c in options[study]))
