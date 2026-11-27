"""Entry point for the Windows exe (PyInstaller) and for `python app.py [files...]`.

    SatelliteRejectionOverlay.exe [files...]             -> window (files pre-loaded)
    SatelliteRejectionOverlay.exe --cli [--png] [--sum] [-o out] files...
                                                          -> headless batch run; log goes to
                                                             the console if there is one, else
                                                             %TEMP%\\satoverlay_cli.log
"""
import os
import sys
import tempfile

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--cli':
        if sys.stdout is None:            # windowed exe: no console attached
            log = open(os.path.join(tempfile.gettempdir(), 'satoverlay_cli.log'), 'w', encoding='utf-8')
            sys.stdout = sys.stderr = log
        from satoverlay.cli import main as cli_main
        try:
            code = cli_main(sys.argv[2:])
        except SystemExit as e:
            code = e.code
        except Exception:                 # noqa: BLE001
            import traceback
            traceback.print_exc()
            code = 1
        sys.stdout.flush()
        sys.exit(code or 0)
    from satoverlay.gui import main
    sys.exit(main())
