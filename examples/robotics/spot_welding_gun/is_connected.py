"""
Logs whether a spot-welding gun is connected, before and after connecting.

Supports Isaac Sim only.

Usage:
    python is_connected.py --prim_path <PRIM_PATH>

Note:
    Unlike the robot's is_connected(), a tool's is_connected is a property. The gun
    reports True while it is connected to Isaac Sim.
"""

import argparse
from loguru import logger

from telekinesis.synapse.tools.welding_guns import isaacsim


def main(prim_path: str) -> None:
    """Log is_connected before and after connecting."""

    # ===================== Create Gun ==========================================
    gun = isaacsim.SpotWeldingGun()
    logger.info(f"is_connected before connect(): {gun.is_connected}")

    try:
        # ===================== Connect Gun =====================================
        gun.connect(simulation_prim_path=prim_path)

        # ==================== Run Skill ========================================
        logger.success(f"is_connected after connect(): {gun.is_connected}")
    except RuntimeError as e:
        logger.error(f"Connection failed: {e}")
    finally:
        gun.shutdown()
    logger.info(f"is_connected after shutdown(): {gun.is_connected}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Check spot-welding gun connection status")
    p.add_argument("--prim_path", type=str, default="/World/spot_welding_gun_modelled",
                   help='Isaac Sim gun prim path, e.g. "/World/spot_welding_gun_modelled"')
    args = p.parse_args()

    main(prim_path=args.prim_path)
