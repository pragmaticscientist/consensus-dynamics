"""Print before third-party imports and retain stacks during bounded startup."""
import faulthandler
import os
import sys
import time

if __name__ == '__main__':
    print(f'vllm_startup_import_begin epoch={time.time()} pid={os.getpid()}', flush=True)
    faulthandler.enable()
    faulthandler.dump_traceback_later(180, repeat=True)
    from vllm.entrypoints.cli.main import main
    print(f'vllm_startup_import_complete epoch={time.time()}', flush=True)
    faulthandler.cancel_dump_traceback_later()
    sys.exit(main())
