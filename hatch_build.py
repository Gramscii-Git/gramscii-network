"""Refuses to package gramscii-network without its phone app, which web/build.sh builds."""

from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
    def initialize(self, version: str, build_data: dict) -> None:
        if version == "editable":
            return
        if not (Path(self.root) / "src/gramscii_network/web/index.html").exists():
            raise RuntimeError("the phone app is not built: run web/build.sh first")
