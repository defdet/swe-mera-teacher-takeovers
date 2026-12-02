import os
if os.environ.get('SWEMERA_KV_MODE'):
    try:
        import kv_runtime
        kv_runtime.install()
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(87)
