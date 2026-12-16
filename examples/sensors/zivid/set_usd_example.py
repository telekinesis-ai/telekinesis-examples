"""Load a Zivid 2 M70 into an Isaac Sim stage from a USD asset.

Supports Isaac Sim only.

Usage:
    python set_usd_example.py --prim_path <PRIM_PATH>
    python set_usd_example.py --prim_path <PRIM_PATH> --usd <BUNDLE_URL_OR_PATH>

Note:
    Open Isaac Sim before running this. The asset is loaded
    only when the camera prim is missing from the open stage. An existing
    prim is used as it is and the configured asset is ignored.
"""

import argparse

from loguru import logger

from telekinesis.medulla.cameras import zivid


def main(prim_path: str, usd: str) -> None:
    """Load a camera from a USD asset, connect to it and capture one image."""

    # ===================== Create Camera ======================================
    camera = zivid.Zivid2M70(name="my_simulated_zivid")

    try:
        # ==================== Run Skill =======================================
        camera.set_usd(usd)

        # ===================== Connect Camera =================================
        camera.connect(simulation_prim_path=prim_path)
        logger.success(f"Connected to camera at {prim_path}.")

        image = camera.capture_image()
        if image is not None:
            logger.success("Captured an image from the simulated camera.")
    except (ConnectionError, RuntimeError, TypeError) as e:
        logger.error(f"Error occurred: {e}")
    finally:
        camera.disconnect()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Set a camera USD asset")
    p.add_argument(
        "--prim_path",
        type=str,
        default="/World/Zivid_2_M70",
        help="Isaac Sim camera prim path",
    )
    p.add_argument(
        "--usd",
        type=str,
        default="https://assets.telekinesis.ai/usd/cameras/Zivid/Zivid_2_M70.zip",
        help="HTTP(S) bundle URL or local .usd, directory, or .zip path",
    )
    args = p.parse_args()

    main(prim_path=args.prim_path, usd=args.usd)
