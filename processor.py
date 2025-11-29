import cv2
import numpy as np

def draw_dashed_arrow(img, pt1, pt2, color, thickness=1, dash_len=5):
    dist = np.sqrt((pt1[0]-pt2[0])**2 + (pt1[1]-pt2[1])**2)
    if dist == 0:
        return
    
    # Normalized vector
    vx = (pt2[0] - pt1[0]) / dist
    vy = (pt2[1] - pt1[1]) / dist
    
    curr_dist = 0
    draw = True
    
    while curr_dist < dist:
        next_dist = min(curr_dist + dash_len, dist)
        p1 = (int(pt1[0] + vx * curr_dist), int(pt1[1] + vy * curr_dist))
        p2 = (int(pt1[0] + vx * next_dist), int(pt1[1] + vy * next_dist))
        
        if draw:
            cv2.line(img, p1, p2, color, thickness)
        
        curr_dist = next_dist
        draw = not draw
    
    # Draw arrow head
    cv2.arrowedLine(img, pt1, pt2, color, thickness, tipLength=0.3)

def calculate_polygon_area(points):
    """
    Calculate the area of a polygon using the Shoelace formula.
    
    Args:
        points: List of (x, y) tuples representing polygon vertices
        
    Returns:
        Area in square pixels
    """
    if len(points) < 3:
        return 0.0
    
    n = len(points)
    area = 0.0
    
    for i in range(n):
        j = (i + 1) % n
        area += points[i][0] * points[j][1]
        area -= points[j][0] * points[i][1]
    
    return abs(area) / 2.0

def process_video(input_path, output_path, lines_data=None):
    cap = cv2.VideoCapture(input_path)
    
    if not cap.isOpened():
        raise Exception("Could not open video file")
        
    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # Define codec
    try:
        fourcc = cv2.VideoWriter_fourcc(*'avc1') 
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    except:
        print("avc1 codec not found, falling back to mp4v")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    ret, first_frame = cap.read()
    if not ret:
        raise Exception("Could not read first frame")
        
    prev_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
    
    # If lines are provided, setup tracking
    if lines_data and len(lines_data) > 0:
        # Check if this is Diamond Mode (exactly 1 line with 4 points)
        is_diamond_mode = (len(lines_data) == 1 and len(lines_data[0]) == 4)
        
        if is_diamond_mode:
            # DIAMOND AREA MEASUREMENT MODE
            print("Diamond mode detected - will track 4 vertices and calculate area")
            
            # Convert to pixel coordinates
            diamond_points = [(int(p['x'] * width), int(p['y'] * height)) for p in lines_data[0]]
            
            # Setup tracking points (just the 4 vertices)
            p0 = np.array([[pt[0], pt[1]] for pt in diamond_points], dtype=np.float32).reshape(-1, 1, 2)
            
            # Storage for area measurements and tracking data
            areas = []
            frame_indices = []
            tracked_vertices = []  # Store vertices for each frame
            
            # LK params
            lk_params = dict(winSize=(21, 21),
                            maxLevel=3,
                            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
            
            frame_idx = 0
            
            # First pass: Track points and calculate areas
            print("First pass: Tracking diamond vertices...")
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                if p0 is not None and len(p0) == 4:
                    # Calculate Optical Flow
                    p1, st, err = cv2.calcOpticalFlowPyrLK(prev_gray, frame_gray, p0, None, **lk_params)
                    
                    # Check if all 4 points tracked successfully
                    if p1 is not None and np.sum(st) == 4:
                        # Get current diamond vertices
                        current_vertices = [(int(pt[0][0]), int(pt[0][1])) for pt in p1]
                        
                        # Calculate area
                        area = calculate_polygon_area(current_vertices)
                        areas.append(area)
                        frame_indices.append(frame_idx)
                        tracked_vertices.append(current_vertices)
                        
                        # Update for next frame
                        p0 = p1.copy()
                    else:
                        # Tracking failed, use previous vertices if available
                        if len(tracked_vertices) > 0:
                            # Use previous area and vertices
                            areas.append(areas[-1])
                            frame_indices.append(frame_idx)
                            tracked_vertices.append(tracked_vertices[-1])
                        else:
                            # First frame tracking failed - skip this frame
                            # Don't append anything, just continue
                            pass
                
                prev_gray = frame_gray.copy()
                frame_idx += 1
            
            # Calculate statistics
            if len(areas) > 0:
                # Filter out any 0 values from failed tracking
                valid_areas = [a for a in areas if a > 0]
                
                if len(valid_areas) > 0:
                    max_area = max(valid_areas)
                    min_area = min(valid_areas)
                    percentages = [(a / max_area * 100) if max_area > 0 else 100 for a in areas]
                    
                    print(f"\nArea Analysis:")
                    print(f"  Max Area: {max_area:.2f} px²")
                    print(f"  Min Area: {min_area:.2f} px²")
                    print(f"  Constriction: {((max_area - min_area) / max_area * 100):.2f}%")
                    print(f"  Frames processed: {len(areas)}")
                    print(f"  Valid frames: {len(valid_areas)}")
                else:
                    print("\nError: No valid area measurements")
                    max_area = 1
                    min_area = 1
                    percentages = [100] * len(areas)
                
                # Second pass: Reprocess video with visualizations
                print("\nSecond pass: Adding visualizations...")
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                
                # Graph dimensions
                graph_width = 300
                graph_height = 150
                graph_margin = 20
                graph_x = width - graph_width - graph_margin
                graph_y = height - graph_height - graph_margin
                
                for frame_idx in range(len(areas)):
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    percentage = percentages[frame_idx]
                    vertices = tracked_vertices[frame_idx]
                    
                    # Calculate color based on percentage (green at 100%, red at minimum)
                    # Normalize: 0 = red, 1 = green
                    normalized = (percentage - min(percentages)) / (max(percentages) - min(percentages)) if max(percentages) > min(percentages) else 1.0
                    # BGR format: transition from blue-ish red to green
                    color_b = int((1 - normalized) * 100)
                    color_g = int(normalized * 255)
                    color_r = int((1 - normalized) * 255)
                    diamond_color = (color_b, color_g, color_r)
                    
                    # Draw diamond with color gradient
                    pts = np.array(vertices, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(frame, [pts], True, diamond_color, 3, cv2.LINE_AA)
                    
                    # Draw semi-transparent fill
                    overlay = frame.copy()
                    cv2.fillPoly(overlay, [pts], diamond_color)
                    cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
                    
                    # Draw vertices
                    for pt in vertices:
                        cv2.circle(frame, pt, 5, (255, 255, 255), -1)
                        cv2.circle(frame, pt, 4, diamond_color, -1)
                    
                    # Statistics Summary Panel (top-left)
                    summary_x = 20
                    summary_y = 20
                    summary_width = 280
                    summary_height = 140
                    
                    # Semi-transparent background for summary
                    overlay = frame.copy()
                    cv2.rectangle(overlay, (summary_x, summary_y), 
                                (summary_x + summary_width, summary_y + summary_height), (0, 0, 0), -1)
                    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
                    
                    # Border for summary panel
                    cv2.rectangle(frame, (summary_x, summary_y), 
                                (summary_x + summary_width, summary_y + summary_height), (255, 255, 255), 2)
                    
                    # Title
                    cv2.putText(frame, "RESUMEN DE CONTRACCION", (summary_x + 10, summary_y + 25), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    
                    # Calculate constriction percentage
                    constriction_pct = ((max_area - min_area) / max_area * 100) if max_area > 0 else 0
                    
                    # Display statistics
                    stats_y = summary_y + 50
                    line_spacing = 25
                    
                    # Area Actual
                    cv2.putText(frame, f"Area Actual: {percentage:.1f}%", 
                              (summary_x + 10, stats_y), cv2.FONT_HERSHEY_SIMPLEX, 
                              0.5, (0, 255, 255), 1)
                    
                    # Area Maxima (100%)
                    cv2.putText(frame, f"Area Maxima: 100.0%", 
                              (summary_x + 10, stats_y + line_spacing), cv2.FONT_HERSHEY_SIMPLEX, 
                              0.5, (0, 255, 0), 1)
                    
                    # Area Minima
                    cv2.putText(frame, f"Area Minima: {min(percentages):.1f}%", 
                              (summary_x + 10, stats_y + line_spacing * 2), cv2.FONT_HERSHEY_SIMPLEX, 
                              0.5, (0, 0, 255), 1)
                    
                    # Contraccion Maxima
                    cv2.putText(frame, f"Contraccion Max: {constriction_pct:.1f}%", 
                              (summary_x + 10, stats_y + line_spacing * 3), cv2.FONT_HERSHEY_SIMPLEX, 
                              0.5, (255, 165, 0), 2)
                    
                    # Draw graph panel (bottom-right)
                    # Background
                    cv2.rectangle(frame, (graph_x, graph_y), 
                                (graph_x + graph_width, graph_y + graph_height), (0, 0, 0), -1)
                    cv2.rectangle(frame, (graph_x, graph_y), 
                                (graph_x + graph_width, graph_y + graph_height), (255, 255, 255), 2)
                    
                    # Graph title
                    cv2.putText(frame, "Area %", (graph_x + 10, graph_y + 20), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    
                    # Plot area data
                    plot_height = graph_height - 40
                    plot_y_start = graph_y + 30
                    
                    min_pct = min(percentages)
                    max_pct = max(percentages)
                    pct_range = max_pct - min_pct if max_pct > min_pct else 1
                    
                    for i in range(min(frame_idx, len(percentages) - 1)):
                        x1 = graph_x + int((i / len(percentages)) * graph_width)
                        x2 = graph_x + int(((i + 1) / len(percentages)) * graph_width)
                        
                        y1 = plot_y_start + plot_height - int(((percentages[i] - min_pct) / pct_range) * plot_height)
                        y2 = plot_y_start + plot_height - int(((percentages[i + 1] - min_pct) / pct_range) * plot_height)
                        
                        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    # Current position indicator
                    current_x = graph_x + int((frame_idx / len(percentages)) * graph_width)
                    cv2.line(frame, (current_x, plot_y_start), 
                           (current_x, plot_y_start + plot_height), (0, 0, 255), 2)
                    
                    out.write(frame)
                
                print("Processing complete!")
                
        else:
            # POLYLINE TRACKING MODE (existing code)
            # Prepare tracking points by interpolating along the lines
            track_points = []
            line_indices = [] # To know which point belongs to which line
            
            for line_idx, line in enumerate(lines_data):
                if len(line) < 2:
                    continue
                    
                # Convert to pixel coordinates
                pixel_points = [(int(p['x'] * width), int(p['y'] * height)) for p in line]
            
                # Interpolate
                for i in range(len(pixel_points) - 1):
                    p1 = np.array(pixel_points[i])
                    p2 = np.array(pixel_points[i+1])
                    
                    dist = np.linalg.norm(p2 - p1)
                    num_samples = int(dist / 5) + 1 # Sample every 5 pixels
                    
                    for t in np.linspace(0, 1, num_samples, endpoint=(i == len(pixel_points)-2)):
                        pt = p1 + t * (p2 - p1)
                        track_points.append([[np.float32(pt[0]), np.float32(pt[1])]])
                        line_indices.append(line_idx)
            
            p0 = np.array(track_points, dtype=np.float32)
            initial_p0 = p0.copy() # Store initial points for anchoring
            
            # Calculate initial segment lengths for topology preservation
            line_segment_lengths = {} # line_idx -> list of lengths
            unique_lines_init = np.unique(line_indices)
            for l_idx in unique_lines_init:
                indices = [i for i, x in enumerate(line_indices) if x == l_idx]
                lengths = []
                for i in range(len(indices) - 1):
                    pt1 = p0[indices[i]].flatten()
                    pt2 = p0[indices[i+1]].flatten()
                    dist = np.linalg.norm(pt2 - pt1)
                    lengths.append(dist)
                line_segment_lengths[l_idx] = lengths

            # LK params
            lk_params = dict( winSize  = (21, 21),
                              maxLevel = 3,
                              criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
            
            # Colors for lines
            colors = [(0, 255, 255), (0, 255, 0), (255, 0, 255), (255, 255, 0)]
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                    
                frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                if p0 is not None and len(p0) > 0:
                    # Calculate Optical Flow (Forward)
                    p1, st, err = cv2.calcOpticalFlowPyrLK(prev_gray, frame_gray, p0, None, **lk_params)
                    
                    # Calculate Optical Flow (Backward) for Error Checking
                    p0r, st_back, err_back = cv2.calcOpticalFlowPyrLK(frame_gray, prev_gray, p1, None, **lk_params)
                    
                    # Calculate Forward-Backward Error
                    d = abs(p0 - p0r).reshape(-1, 2).max(-1)
                    fb_status = d < 10.0 # Relaxed threshold to 10.0 pixels to prevent disappearing lines
                    
                    # Combine status
                    combined_status = st.flatten() & st_back.flatten() & fb_status
                    
                    if p1 is not None:
                        good_new_list = []
                        unique_lines = np.unique(line_indices)
                        
                        for l_idx in unique_lines:
                            indices = [i for i, x in enumerate(line_indices) if x == l_idx]
                            
                            line_st = combined_status[indices]
                            line_p1 = p1[indices]
                            line_p0 = p0[indices]
                            
                            # ANCHORING & RIGID SHAPE LOGIC
                            # To prevent "deforms too much", we treat each arm as a rigid body that can rotate and scale.
                            # We use the optical flow of all points to determine the best rotation/scale.
                            
                            mid_idx = len(indices) // 2
                            vertex = initial_p0[indices[mid_idx]].flatten()
                            
                            # Split into two arms: Left (Start to Vertex) and Right (Vertex to End)
                            # We process them separately to allow the "Abanico" to open/close
                            
                            arms_indices = [
                                indices[:mid_idx+1],      # Left Arm (includes vertex)
                                indices[mid_idx:]         # Right Arm (includes vertex)
                            ]
                            
                            reconstructed_points = [None] * len(indices)
                            
                            # Place Vertex (Fixed)
                            reconstructed_points[mid_idx] = vertex
                            
                            for arm_idxs in arms_indices:
                                if len(arm_idxs) < 2: continue
                                
                                # Get Initial Points for this arm
                                arm_p0_init = initial_p0[arm_idxs].reshape(-1, 2)
                                
                                # Get Currently Tracked Points (Noisy)
                                # We filter by status
                                arm_st = combined_status[arm_idxs].flatten()
                                arm_p1_tracked = p1[arm_idxs].reshape(-1, 2)
                                
                                # We need at least a few valid points to estimate motion
                                valid_mask = arm_st == 1
                                if np.sum(valid_mask) < 2:
                                    # Not enough points, keep arm at initial position (or previous?)
                                    # For now, snap to initial
                                    for k, global_idx in enumerate(arm_idxs):
                                        # Map local k to global index in reconstructed_points
                                        # We need to find where global_idx is in the main list
                                        # indices maps 0..N to global_idx
                                        # We can just use the value directly
                                        local_in_main = indices.index(global_idx)
                                        reconstructed_points[local_in_main] = initial_p0[global_idx].flatten()
                                    continue
                                    
                                # Calculate Centroid of Initial vs Tracked (Valid only)
                                # Relative to Vertex!
                                vec_init = arm_p0_init[valid_mask] - vertex
                                vec_curr = arm_p1_tracked[valid_mask] - vertex
                                
                                # We want to find R and s such that: vec_curr ~ s * R * vec_init
                                # Simplified: Compare the weighted average vectors
                                # Mean Vector
                                mean_vec_init = np.mean(vec_init, axis=0)
                                mean_vec_curr = np.mean(vec_curr, axis=0)
                                
                                # Calculate Scale
                                dist_init = np.linalg.norm(mean_vec_init)
                                dist_curr = np.linalg.norm(mean_vec_curr)
                                
                                if dist_init < 1e-6: scale = 1.0
                                else: scale = dist_curr / dist_init
                                
                                # Limit scale to prevent explosion (e.g., 0.5x to 1.5x)
                                scale = np.clip(scale, 0.8, 1.2) 
                                
                                # Calculate Rotation (Angle difference)
                                angle_init = np.arctan2(mean_vec_init[1], mean_vec_init[0])
                                angle_curr = np.arctan2(mean_vec_curr[1], mean_vec_curr[0])
                                rotation_angle = angle_curr - angle_init
                                
                                # Construct Rotation Matrix
                                c, s = np.cos(rotation_angle), np.sin(rotation_angle)
                                R = np.array(((c, -s), (s, c)))
                                
                                # Apply Transform to ALL Initial Points of the arm (to preserve shape)
                                # P_new = Vertex + s * R * (P_init - Vertex)
                                
                                all_vec_init = arm_p0_init - vertex
                                # Rotate
                                rotated = np.dot(all_vec_init, R.T)
                                # Scale and Translate
                                transformed = vertex + scale * rotated
                                
                                # Store in result list
                                for k, global_idx in enumerate(arm_idxs):
                                    local_in_main = indices.index(global_idx)
                                    reconstructed_points[local_in_main] = transformed[k]

                            current_line_points = reconstructed_points

                            # ANGLE CALCULATION & VISUALIZATION (Removed as per user request)
                            # The rigid shape logic above handles the movement correctly.
                            
                            # Add to global list
                            for pt in current_line_points:
                                if pt is not None:
                                    good_new_list.append(pt.reshape(1, 2))
                                else:
                                    # Should not happen, but fallback
                                    good_new_list.append(initial_p0[indices[0]].reshape(1, 2)) # Dummy
                            
                            pts = np.array(current_line_points, dtype=np.int32).reshape((-1, 1, 2))
                            color = colors[l_idx % len(colors)]
                            cv2.polylines(frame, [pts], False, color, 3, cv2.LINE_AA)
                        
                        out.write(frame)
                        prev_gray = frame_gray.copy()
                        p0 = np.array(good_new_list, dtype=np.float32).reshape(-1, 1, 2)
                    else:
                        out.write(frame)
                        prev_gray = frame_gray.copy()
                else:
                    out.write(frame)
                    prev_gray = frame_gray.copy()

    else:
        # Fallback to Dense Optical Flow
        hsv = np.zeros_like(first_frame)
        hsv[..., 1] = 255
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, first_frame = cap.read()
        prev_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            hsv[..., 0] = ang * 180 / np.pi / 2
            hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
            rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
            combined = cv2.addWeighted(frame, 0.9, rgb, 0.1, 0)
            out.write(combined)
            prev_gray = gray
        
    cap.release()
    out.release()
