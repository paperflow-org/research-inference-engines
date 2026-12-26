"""Print the settings the installed version of a program accepts, with their defaults.

Usage: python3 dump_settings.py module:name [module:name ...]
A name may be a dataclass, a pydantic model, a class (its constructor) or a function.
"""
import dataclasses, importlib, inspect, sys


def short(value):
    return repr(value)[:160]


def show(spec):
    print(f"\n## {spec}")
    module, _, name = spec.partition(":")
    obj = importlib.import_module(module)
    for part in name.split("."):
        obj = getattr(obj, part)
    if dataclasses.is_dataclass(obj):
        for f in dataclasses.fields(obj):
            if f.default is not dataclasses.MISSING:
                default = f.default
            elif f.default_factory is not dataclasses.MISSING:
                default = f.default_factory()
            else:
                default = "required"
            print(f"{f.name}: {str(f.type)[:100]} = {short(default)}")
    elif hasattr(obj, "model_fields"):
        for key, f in obj.model_fields.items():
            default = f.default_factory() if f.default_factory else f.default
            print(f"{key}: {str(f.annotation)[:100]} = {short(default)}")
    elif callable(obj):
        for p in inspect.signature(obj).parameters.values():
            print(f"{p}"[:260])
    else:
        print(short(obj))


for spec in sys.argv[1:]:
    try:
        show(spec)
    except Exception as e:
        print(f"FAILED {type(e).__name__}: {e}"[:400])
