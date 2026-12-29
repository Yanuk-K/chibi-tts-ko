"""The ``chibi-tts`` / ``chibi-tts-ko`` command: one subcommand per task, each loaded only when it runs."""
import importlib
import sys

COMMANDS = {
    "speak": ("chibi_tts.infer", "main", "read Korean text aloud into a WAVE file"),
    "prepare": (None, None, "make training data: prepare dataset | import-dataset"),
    "train": ("chibi_tts.train", "main", "train a new model, continue a run, or start one from another run's state"),
    "checkpoint": ("chibi_tts.train", "checkpoint_main", "write the checkpoint folder of a training state"),
    "evaluate": ("chibi_tts.evaluate", "main", "compare a model's Korean speech with its teacher's"),
    "add-voice": ("chibi_tts.voice", "main", "add a Korean voice to a trained model from a recording"),
    "export-onnx": ("chibi_tts.export_cli", "main", "export a checkpoint or training state to ONNX Runtime"),
}
PREPARE = {"dataset": "chibi_tts.prepare.dataset", "import-dataset": "chibi_tts.prepare.import_dataset"}


def usage():
    lines = ["usage: chibi-tts-ko <command> [options]", ""]
    lines += [f"  {name:<11}{summary}" for name, (_, _, summary) in COMMANDS.items()]
    lines += ["", "Run 'chibi-tts-ko <command> --help' for a command's options."]
    return "\n".join(lines)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(usage())
        return 0 if argv else 2
    if argv[0] not in COMMANDS:
        print(f"chibi-tts-ko: unknown command {argv[0]!r}\n\n{usage()}", file=sys.stderr)
        return 2
    if argv[0] == "prepare":
        if len(argv) < 2 or argv[1] not in PREPARE:
            print(f"usage: chibi-tts-ko prepare {{{','.join(PREPARE)}}} [options]", file=sys.stderr)
            return 2
        return importlib.import_module(PREPARE[argv[1]]).main(argv[2:])
    module, function, _ = COMMANDS[argv[0]]
    return getattr(importlib.import_module(module), function)(argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
