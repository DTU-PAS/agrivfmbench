import argparse
import sys


class RecipeParser(argparse.ArgumentParser):
    def __init__(self, *args, frozen=None, **kwargs):
        kwargs.setdefault("allow_abbrev", False)
        super().__init__(*args, **kwargs)
        self.frozen = frozen or {}

    def parse_known_args(self, args=None, namespace=None):
        ns, extra = super().parse_known_args(args, namespace)
        if getattr(ns, "freeze_backbone", False):
            argv = sys.argv[1:] if args is None else list(args)
            given = {
                a.dest
                for a in self._actions
                for s in a.option_strings
                if any(x == s or x.startswith(s + "=") for x in argv)
            }
            for k, v in self.frozen.items():
                if k not in given:
                    setattr(ns, k, v)
        return ns, extra
