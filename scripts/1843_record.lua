capture_file               =   "live_000247"

--TODO: edit this path!!
SAVE_DATA_PATH = "C:\\\\Users\\\\benam\\\\Desktop\\\\radarProject\\\\com-405-radar-project-main\\\\tmp\\\\live_capture\\\\" .. capture_file .. ".bin"

ar1.CaptureCardConfig_StartRecord(SAVE_DATA_PATH, 1)
ar1.StartFrame()

