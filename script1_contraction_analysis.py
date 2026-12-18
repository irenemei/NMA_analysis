"""
Segment assembloids in a brightfield video with SAM2 and track the largest-contour area over time.

Authors and contributions
--------------------------
Irene Mei    — conceived the analysis; adapted and extended the script,
               implemented it to run on the HPC cluster.
Christophe Avenel — suggested the SAM2-based approach and contributed
                to the original script.

Part of  2026.
Contact: irene.mei@dbb.su.se
"""


"""
Segment assembloids in a brightfield video with SAM2 and track the
largest-contour area over time (contraction readout).
 
Usage:
    python sam2_contractions_analysis.py VIDEO.avi \
        --checkpoint /path/to/sam2.1_hiera_small.pt \
        --config configs/sam2.1/sam2.1_hiera_s.yaml
 
Outputs (written next to the video, in VIDEO_results/):
    - annotated frames (contour overlaid)
    - area_list.txt
    - <video>_contours.npz   (frames + contour coordinates)
    - <video>_contractions.csv  (frame, area in pixels)
    - <video>_contours.csv
    - <video>_original_contractions.pdf  (raw area trace)
"""
# Standard library imports

import os
import csv
import sys
import argparse
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from tqdm import tqdm
import supervision as sv
 
from sam2.build_sam import build_sam2_video_predictor




def video_to_jpegs (video_path, output_folder, start_idx, end_idx, scale_factor):
    """
    Decode the video to JPEG frames, downsampled by scale factor.
    Returns the frames folder and sorted list of frame paths.
    """
    # Create the output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    # Create a temporary folder for storing frames
    video_name = os.path.basename(video_path).replace(".avi", "_frames")
    os.makedirs(f"{output_folder}/tmp", exist_ok=True)
    # Empty the output folder from a previous run
    for f in Path(f"{output_folder}/tmp/").glob("*/*.jpeg"):
        os.remove(f)

    source_frames = f"{output_folder}/tmp/{video_name}"
    os.makedirs(source_frames, exist_ok=True)

    frames_generator = sv.get_video_frames_generator(video_path, start=start_idx, end=end_idx)
    images_sink = sv.ImageSink(
        target_dir_path=source_frames,
        overwrite=True,
        image_name_pattern="{:05d}.jpeg",
    )

    with images_sink:
        for frame in frames_generator:
            frame = sv.scale_image(frame, scale_factor)
            images_sink.save_image(frame)

    source_frame_path = sorted(sv.list_files_with_extensions(source_frames, extensions=["jpeg"]))
    return source_frames, source_frame_path





def get_seeds (source_frames, num_points=30, positive=True):
    """
    Get random points from the first frame of the video.
    The first frame is cropped top/bottom (to drop nicely the edges), thresholded,
    and the largest object is taken as the assembloid. Points are then sampled
    at random from inside that object (positive=True) or from the background
    (positive=False).
    Args:
        source_frames (str): Path to the folder containing the extracted frames.
    Returns:
        list: List of tuples containing the coordinates of the random points.
    """
    #np.random.seed(42)  # or any number you choose
    top_crop = 55  # pixels cropped from the top (well edge)
    bottom_crop = 55  # pixels cropped from the top (well edge)
    
    first_frame = cv2.imread(source_frames[0])
    first_frame = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
    height, width = first_frame.shape
    cropped_frame = first_frame[top_crop:height - bottom_crop, :]

    # adaptive threshold -> binary mask (handles uneven background illumination)
    binary = cv2.adaptiveThreshold(
        cropped_frame,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=151,
        C=2
    )

    # Clean small noise, then keep only the largest object that is the assembloid
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    cleaned_mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    # Find the biggest object in the mask and remove the rest
    # Detect all contours
    contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    largest_contour = max(contours, key=cv2.contourArea, default=None)
    if largest_contour is not None:
        # Create a mask for the largest contour
        mask = np.zeros_like(cleaned_mask)
        cv2.drawContours(mask, [largest_contour], -1, 255, -1)
        # Fill the mask with white color
        cleaned_mask[mask == 0] = 0

    # for background points, invert so we sample outside the assembloid
    if not positive:
        # Invert the mask to get the background
        cleaned_mask = cv2.bitwise_not(cleaned_mask)
    cv2.imwrite(f"./tmp_mask.png", cleaned_mask)
    
    # erode so points sit well inside the region, not on its edge
    cleaned_mask =  cv2.morphologyEx(cleaned_mask, cv2.MORPH_ERODE, kernel)
    # Extract random n points from inside the mask
    # Get the coordinates of the points inside the mask
    points = np.column_stack(np.where(cleaned_mask > 0))
    points = points[np.random.choice(points.shape[0], num_points, replace=False)]
    # Convert points to list of tuples of int
    points = [[int(p[1]), int(p[0]) + top_crop] for p in points]
    #color_frame = cv2.imread(source_frames[0])
    # Draw points on the first frame for debugging
    for point in points:
        cv2.circle(first_frame, (point[0], point[1]), 5, (0, 255, 0), -1)  # Green circle
    # Save the first frame with points
    cv2.imwrite(f"./tmp_{positive}.png", first_frame)
    return points

def run_video (video_path, start_idx, end_idx, scale_factor, output_folder, sam2_checkpoint, model_cfg, device="cuda"):
    """
    Run the video processing pipeline. Segment every frame with SAM2 and record the largest - contour area
    Args:
        video_path (str): Path to the input video file.
        start_idx (int): Starting index for frame extraction.
        end_idx (int): Ending index for frame extraction.
        scale_factor (float): Scaling factor for resizing frames.
        output_folder (str): Path to the output folder where annotated frames will be saved.
    """
    video_name = os.path.basename(video_path).replace(".avi", "_frames")
    source_frames, source_frame_path = video_to_jpegs(video_path, output_folder, start_idx, end_idx, scale_factor)

    predictor = build_sam2_video_predictor(model_cfg, sam2_checkpoint, device=device)

    inference_state = predictor.init_state(
        video_path=source_frames,
        async_loading_frames=True,
        offload_video_to_cpu=True,
        offload_state_to_cpu=False
    )
    predictor.reset_state(inference_state)

    # Get random points from the first frame
    num_points = 20
    points = get_seeds(source_frame_path, num_points=num_points)
    labels = [1] * num_points  # All points are foreground
    points += [[4,4]] + get_seeds(source_frame_path, num_points=num_points, positive=False)
    labels += [0] + [0] * num_points  # All points are background


    predictor.add_new_points( #
        inference_state=inference_state,
        frame_idx=0,
        obj_id=1,
        points=points,
        labels=labels
    )

    area_list = []
    contour_list = []
    time_list = []
    # Run propagation and save annotated video
    for frame_idx, _, mask_logits in tqdm(predictor.propagate_in_video(inference_state), total=len(source_frame_path)):
        masks = (mask_logits > 0.0).cpu().numpy()
        masks = masks.squeeze().astype(np.uint8)

        contours_sam, _ = cv2.findContours(masks, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        largest_contours_sam = max(contours_sam, key=cv2.contourArea, default=None)
        area_list.append(cv2.contourArea(largest_contours_sam))
        time_list.append(start_idx + frame_idx)
        contour_list.append(largest_contours_sam)
        # Draw contours on the original frame
        cropped_frame = cv2.imread(source_frame_path[frame_idx])
        cv2.drawContours(cropped_frame, [largest_contours_sam], -1, (0, 255, 0), 2)  # Green outline
        # Add frame number in upper left corner
        cv2.putText(cropped_frame, f"Frame: {frame_idx+start_idx}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        # Add area in bottom left corner
        cv2.putText(cropped_frame, f"Area: {area_list[-1]:.0f}", (10, 500), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        # Save the annotated frame
        cv2.imwrite(f"{output_folder}/{video_name}_annotated_frame_{frame_idx}.png", cropped_frame)

    # Save area_list to a text file
    with open(f"{output_folder}/area_list.txt", "w") as f:
        for area in area_list:
            f.write(f"{area}\n")



    return time_list, area_list, contour_list


def saving_function(output_folder, video_name, time_list, area_list, contour_list):
    """Save contour and area results."""
    np.savez(os.path.join(output_folder, f"{video_name}_contours.npz"),
             frames=np.array(time_list),
             contours=np.array(contour_list, dtype=object))

    with open(os.path.join(output_folder, f"{video_name}_contractions.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Frame", "Area (pixels)"])
        for t, a in zip(time_list, area_list):
            writer.writerow([t, a])

    with open(os.path.join(output_folder, f"{video_name}_contours.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Frame", "Contour (x1, y1, x2, y2, ...)"])
        for t, c in zip(time_list, contour_list):
            flat = c.reshape(-1, 2).flatten().tolist()
            writer.writerow([t] + flat)

    with PdfPages(os.path.join(output_folder, f"{video_name}_original_contractions.pdf")) as pdf:
        plt.figure(figsize=(10, 6))
        plt.plot(time_list, area_list, label="Raw Area")
        plt.title("Contraction Area Over Time")
        plt.xlabel("Frame")
        plt.ylabel("Area (px)")
        plt.legend()
        pdf.savefig()
        plt.close()

# === Main Execution ===
if __name__ == "__main__":
    video_path = sys.argv[1]
    checkpoint_path = "/path/to/sam2.1_hiera_small.pt"
    model_path = "configs/sam2.1/sam2.1_hiera_s.yaml"

    video_name = os.path.splitext(os.path.basename(video_path))[0]
    output_dir = os.path.join(os.path.dirname(video_path), video_name + "_results")

    time_list, area_list, contour_list = run_video(
    video_path=video_path,
    output_folder=output_dir,
    start_idx=0,
    end_idx=None,
    scale_factor=0.25,
    sam2_checkpoint=checkpoint_path,
    model_cfg=model_path
)
    saving_function(output_dir, video_name, time_list, area_list, contour_list)
    print("Finished processing video.")