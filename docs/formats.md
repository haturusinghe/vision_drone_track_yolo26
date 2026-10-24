Raw data:    data/TrainVideos/<seq>.mp4, data/TrainLabels/<seq>.txt   (run all scripts from the repo root)
Splits:      configs/split_{train,val,test}.txt   (frozen, never edit)
MOT GT:      data/mot/<split>/<seq>/gt/gt.txt     frame,id,x,y,w,h,1,1,1  (+ seqinfo.ini)
YOLO labels: data/yolo/labels/<split>/<seq>_<frame:05d>.txt   "0 cx cy w h", normalized center
YOLO images: data/yolo/images/<split>/<seq>_<frame:05d>.jpg   (to be written by extract_frames.py)
Frames:      1-based, every 10th: use parse_labels.sampled_frames(last_labeled_frame, 10)
Never use frames after a sequence's last labeled frame.