"""
Release a spot-welding gun with a single shutdown() call.

Supports Isaac Sim only.

Usage:
    python shutdown.py --prim_path <PRIM_PATH>

Note:
    shutdown() disconnects the gun if it is connected and does nothing otherwise, so it
    raises no error after a connection that failed or when called twice.
"""

import argparse
from loguru import logger

from telekinesis.synapse.tools.welding_guns import isaacsim


def main(prim_path: str) -> None:
    """Connect the gun, then release it with a single shutdown() call."""

    # ===================== Create Gun ==========================================
    gun = isaacsim.SpotWeldingGun()

    # ===================== Connect Gun =========================================
    gun.connect(simulation_prim_path=prim_path)
    logger.info(f"Connected: {gun.is_connected}")

    # ==================== Run Skill ============================================
    # Disconnects the gun, so no disconnect() call is needed
    gun.shutdown()
    logger.success(f"Gun shut down. Connected: {gun.is_connected}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Release the spot-welding gun with shutdown()")
    p.add_argument("--prim_path", type=str, default="/World/spot_welding_gun_modelled",
                   help='Isaac Sim gun prim path, e.g. "/World/spot_welding_gun_modelled"')
    args = p.parse_args()

    main(prim_path=args.prim_path)
