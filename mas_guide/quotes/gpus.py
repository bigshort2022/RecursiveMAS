"""Maintained table of NVIDIA GPU models that can appear in an Offer.

Each catalog `AcceleratorName` maps to one canonical model id and the card's
marketed memory (integer GB, the figure on the vendor's spec sheet). VRAM never
comes from the catalog's `GpuInfo` column: providers fill it inconsistently
(RunPod writes `'SizeInMiB': 80` for an 80 GB card, others write 40960 for a
40 GB card, Azure writes only the model name).

Units: `vram_gib` holds that marketed figure. Vendors' GPU "GB" is in practice the
physical memory in GiB (an "80 GB" A100 has 80 GiB of HBM2e), so it is compared with
peaks measured in GiB. It is not what a process can allocate: ECC and driver
reservations take a few percent, which Quotes subtract (`quote.USABLE_VRAM_FRACTION`).

Maintenance rule: a name that is not in `ALIASES` is skipped and reported by the
catalog loader (`CatalogResult.skipped_accelerators`), never guessed. To support
a new name, add it here with a comment naming the card it denotes. Where a bare
name covers several memory sizes, the table uses the smallest size unless the
provider's own naming (`OVERRIDES`) says otherwise: understating VRAM can only
hide an Offer, overstating it would quote a GPU that runs out of memory.
Training needs CUDA, so AMD, Inferentia, Trainium, FPGA and TPU names are
deliberately absent.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Gpu:
    model: str
    vram_gib: int


MODELS = {
    gpu.model: gpu
    for gpu in (
        Gpu("A10", 24),
        Gpu("A10G", 24),
        Gpu("A30", 24),
        Gpu("A40", 48),
        Gpu("A100-40GB", 40),
        Gpu("A100-80GB", 80),  # PCIe board (RunPod's GpuInfo calls it "A100 PCIe")
        Gpu("A100-80GB-SXM", 80),
        Gpu("B200", 180),  # HGX/DGX B200: 1,440 GB per 8 GPUs
        Gpu("B300", 288),
        Gpu("GH200", 96),  # 96 GB HBM3 edition; the 144 GB HBM3e edition has its own name
        Gpu("H100-PCIe", 80),
        Gpu("H100-SXM", 80),
        Gpu("H100-NVL", 94),
        Gpu("H200", 141),
        Gpu("H200-SXM", 141),
        Gpu("K80", 12),  # one of the board's two GK210 dies, as clouds expose it
        Gpu("L4", 24),
        Gpu("L40", 48),
        Gpu("L40S", 48),
        Gpu("M60", 8),  # one of the board's two GM204 dies, as clouds expose it
        Gpu("P4", 8),
        Gpu("P100", 16),  # 16 GB edition; the 12 GB edition is not sold by these clouds
        Gpu("Quadro-M4000", 8),
        Gpu("Quadro-P4000", 8),
        Gpu("Quadro-RTX6000", 24),  # Turing Quadro RTX 6000 (2018)
        Gpu("RTX2000-Ada", 16),
        Gpu("RTX3060", 12),  # 12 GB desktop edition; the rare 8 GB edition can't meet any Step anyway
        Gpu("RTX3070", 8),
        Gpu("RTX3090", 24),
        Gpu("RTX4000-Ada", 20),
        Gpu("RTX4090", 24),
        Gpu("RTX5090", 32),
        Gpu("RTX5880-Ada", 48),
        Gpu("RTX6000-Ada", 48),
        Gpu("RTXA4000", 16),
        Gpu("RTXA4500", 20),
        Gpu("RTXA5000", 24),
        Gpu("RTXA6000", 48),
        Gpu("RTXPRO4500", 32),
        Gpu("RTXPRO6000", 96),  # Blackwell server edition
        Gpu("RTXPRO6000-WS", 96),  # Blackwell workstation edition
        Gpu("RTXPRO6000-MIG-24GB", 24),  # one MIG slice of an RTX PRO 6000: the slice's memory
        Gpu("T4", 16),
        Gpu("T4g", 16),  # AWS G5g: T4G Tensor Core GPU
        Gpu("V100-16GB", 16),
        Gpu("V100-32GB", 32),
    )
}

# Catalog AcceleratorName -> canonical model id.
ALIASES = {
    "A10": "A10",
    "A10G": "A10G",
    "A30": "A30",
    "A40": "A40",
    # Bare "A100" is sold as 40 GB and 80 GB; take 40 GB (see the module docstring).
    "A100": "A100-40GB",
    "A100-40GB": "A100-40GB",
    "A100-80GB": "A100-80GB",
    "A100-80G-PCIe": "A100-80GB",  # Hyperstack's name for the 80 GB PCIe board
    "A100-80GB-SXM": "A100-80GB-SXM",
    "B200": "B200",
    "B300": "B300",
    "B300 288 GB": "B300",
    "GH200": "GH200",
    # Bare "H100": PCIe and SXM both have 80 GB; the plan defaults to PCIe, the
    # slower board, so a runtime scaled from it is never optimistic.
    "H100": "H100-PCIe",
    "H100-80G-PCIe": "H100-PCIe",
    "H100-SXM": "H100-SXM",
    "H100-NVL": "H100-NVL",
    "H200": "H200",
    "H200-SXM": "H200-SXM",
    "K80": "K80",
    "L4": "L4",
    "L40": "L40",
    "L40S": "L40S",
    "M4000": "Quadro-M4000",
    "M60": "M60",
    "P4": "P4",
    "P100": "P100",
    "P4000": "Quadro-P4000",
    "PRO-6000-MIG-24GB": "RTXPRO6000-MIG-24GB",
    "RTX 3070": "RTX3070",
    "RTX PRO 4500": "RTXPRO4500",
    "RTXPRO4500": "RTXPRO4500",
    "RTX PRO 6000 96GB": "RTXPRO6000",
    "RTX-PRO-6000": "RTXPRO6000",
    "RTXPRO6000": "RTXPRO6000",
    "RTXPro6000": "RTXPRO6000",
    "RTXPRO6000-WK": "RTXPRO6000-WS",  # RunPod's GpuInfo: "RTX PRO 6000 WK" (workstation)
    "RTXPRO6000WS": "RTXPRO6000-WS",
    "RTX-6000-Ada": "RTX6000-Ada",
    "RTX6000-Ada": "RTX6000-Ada",
    "RTX6000Ada": "RTX6000-Ada",
    # Bare "RTX6000" is the Turing Quadro RTX 6000 at Lambda, Seeweb and
    # Shadeform (all lambdalabs_RTX6000); Nebius is overridden below.
    "RTX6000": "Quadro-RTX6000",
    "RTX2000-Ada": "RTX2000-Ada",
    "RTX3060": "RTX3060",
    "RTX3090": "RTX3090",
    "RTX4000-Ada": "RTX4000-Ada",
    "RTX4090": "RTX4090",
    "RTX5090": "RTX5090",
    "RTX5880-Ada": "RTX5880-Ada",
    "A4000": "RTXA4000",
    "RTX-A4000": "RTXA4000",
    "RTXA4000": "RTXA4000",
    "RTXA4500": "RTXA4500",
    "A5000": "RTXA5000",
    "RTXA5000": "RTXA5000",
    "A6000": "RTXA6000",
    "RTX-A6000": "RTXA6000",
    "RTXA6000": "RTXA6000",
    "T4": "T4",
    "T4g": "T4g",
    # Bare "V100" is sold as 16 GB and 32 GB; take 16 GB (see the module docstring).
    "V100": "V100-16GB",
    "V100-32GB": "V100-32GB",
}

# Provider naming that pins an ambiguous AcceleratorName to one board.
# (provider or None for any provider, AcceleratorName, lowercase InstanceType
# substring or None for any instance type) -> canonical model id. First match wins.
OVERRIDES = (
    # Instance names such as "1x-H100_NVL-32-65536" (Vast) name the NVL board.
    (None, "H100", "nvl", "H100-NVL"),
    # "gpu_1x_h100_sxm5" (Lambda), "h100-80gb.sxm.1x" (Mithril),
    # "gpu-h100-sxm_1gpu-..." (Nebius), "lambdalabs_H100-sxm5" (Shadeform).
    (None, "H100", "sxm", "H100-SXM"),
    # "ccs-h200.sxm.1x" (Mithril), "gpu-h200-sxm_1gpu-..." (Nebius) name the SXM board.
    (None, "H200", "sxm", "H200-SXM"),
    # AWS sells single H100s only as p5.4xlarge, an SXM5 board (P5 family).
    ("aws", "H100", None, "H100-SXM"),
    # GCP's single H100 attaches only to a3-highgpu-1g, an SXM5 board (A3 family).
    ("gcp", "H100", None, "H100-SXM"),
    # Azure's single H100 is Standard_NC40ads_H100_v5; Microsoft documents the
    # NCads H100 v5 series as H100 NVL with 94 GB.
    ("azure", "H100", None, "H100-NVL"),
    # "denvr_A100-sxm4-80GB", "massedcompute_A100-sxm4-80GB" (Shadeform).
    (None, "A100-80GB", "sxm", "A100-80GB-SXM"),
    # Nebius's "gpu-rtx6000" instances are RTX PRO 6000 Blackwell server boards;
    # Nebius has never offered the 2018 Quadro RTX 6000.
    ("nebius", "RTX6000", None, "RTXPRO6000"),
)


def resolve(provider, accelerator_name, instance_type=""):
    """Return the `Gpu` a catalog row denotes, or None if the name is not in the table."""
    lowered = instance_type.lower()
    for want_provider, name, fragment, model in OVERRIDES:
        if (
            name == accelerator_name
            and want_provider in (None, provider)
            and (fragment is None or fragment in lowered)
        ):
            return MODELS[model]
    model = ALIASES.get(accelerator_name)
    return None if model is None else MODELS[model]
