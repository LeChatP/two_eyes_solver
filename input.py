#!/usr/bin/env python3
"""
Input automation for Nonogram Solver
Uses ADB to tap or swipe on the screen to fill the solution grid.
"""

import subprocess
import time
import json
import argparse

# Grid configuration (Estimated based on extracted clues)
# The grid starts to the right of the row clues (width 190) and below the column clues (height 325 + 160 = 485)
# Adjust these values based on actual screen layout
GRID_START_X = 190  
GRID_START_Y = 490 
# Grid dimensions from parse_clues.py (approximate area where the grid is)
GRID_TOTAL_WIDTH = 874
GRID_TOTAL_HEIGHT = 860

def adb_command(cmd_args):
    subprocess.run(['adb', 'shell', 'input'] + cmd_args)

def adb_tap(x, y):
    """Perform a tap at (x, y) using ADB"""
    print(f"Tap: {x}, {y}")
    adb_command(['tap', str(x), str(y)])

def adb_swipe(start_x, start_y, end_x, end_y, duration=500):
    """Perform a swipe from start to end using ADB"""
    print(f"Swipe: {start_x}, {start_y} -> {end_x}, {end_y}")
    adb_command(['swipe', str(start_x), str(start_y), str(end_x), str(end_y), str(duration)])

def get_cell_dimensions(rows, cols):
    """Calculate cell dimensions based on grid size"""
    cell_width = GRID_TOTAL_WIDTH / cols
    cell_height = GRID_TOTAL_HEIGHT / rows
    return cell_width, cell_height

def get_cell_center(row, col, rows, cols):
    """Calculate the center coordinates of a cell (row, col) - 0-indexed"""
    cell_width, cell_height = get_cell_dimensions(rows, cols)
    
    offset_x = cell_width // 2
    offset_y = cell_height // 2
    
    x = GRID_START_X + (col * cell_width) + offset_x
    y = GRID_START_Y + (row * cell_height) + offset_y
    return int(x), int(y)

def analyze_grid_efficiency(grid):
    """Analyze grid to determine whether row or column iteration is more efficient"""
    if not grid:
        return 'row', 0, 0
    
    rows = len(grid)
    cols = len(grid[0])
    
    # Count operations for row-wise iteration
    row_ops = count_operations_by_rows(grid)
    # Count operations for column-wise iteration  
    col_ops = count_operations_by_columns(grid)
    
    if col_ops['total_score'] < row_ops['total_score']:
        return 'column', col_ops, row_ops
    else:
        return 'row', row_ops, col_ops

def count_operations_by_rows(grid):
    """Count and score operations when iterating by rows"""
    rows = len(grid)
    cols = len(grid[0])
    
    taps = 0
    short_swipes = 0  # 2-4 cells (slow)
    long_swipes = 0   # 5+ cells (fast)
    
    for r in range(rows):
        c = 0
        while c < cols:
            if grid[r][c] == 1:
                start_col = c
                while c < cols and grid[r][c] == 1:
                    c += 1
                length = c - start_col
                
                if length == 1:
                    taps += 1
                elif length <= 4:
                    short_swipes += 1
                else:
                    long_swipes += 1
            else:
                c += 1
    
    # Scoring: taps=1, short_swipes=3 (penalty for being slow), long_swipes=1
    total_score = taps + (short_swipes * 3) + long_swipes
    return {'taps': taps, 'short_swipes': short_swipes, 'long_swipes': long_swipes, 'total_score': total_score}

def count_operations_by_columns(grid):
    """Count and score operations when iterating by columns"""
    rows = len(grid)
    cols = len(grid[0])
    
    taps = 0
    short_swipes = 0
    long_swipes = 0
    
    for c in range(cols):
        r = 0
        while r < rows:
            if grid[r][c] == 1:
                start_row = r
                while r < rows and grid[r][c] == 1:
                    r += 1
                length = r - start_row
                
                if length == 1:
                    taps += 1
                elif length <= 4:
                    short_swipes += 1
                else:
                    long_swipes += 1
            else:
                r += 1
    
    total_score = taps + (short_swipes * 3) + long_swipes
    return {'taps': taps, 'short_swipes': short_swipes, 'long_swipes': long_swipes, 'total_score': total_score}


def input_solution_by_rows(grid):
    """Input solution iterating by rows with optimized swipe/tap logic"""
    rows = len(grid)
    cols = len(grid[0])
    
    for r in range(rows):
        c = 0
        while c < cols:
            if grid[r][c] == 1:
                start_col = c
                while c < cols and grid[r][c] == 1:
                    c += 1
                length = c - start_col
                
                start_x, start_y = get_cell_center(r, start_col, rows, cols)
                
                if length == 1:
                    # Single cell - tap
                    adb_tap(start_x, start_y)
                elif length <= 4:
                    # Short sequences (2-4 cells) - tap each individually (faster than swipe)
                    for col in range(start_col, c):
                        cell_x, cell_y = get_cell_center(r, col, rows, cols)
                        adb_tap(cell_x, cell_y)
                else:
                    # Long sequences (5+ cells) - swipe (efficient for big numbers)
                    end_x, end_y = get_cell_center(r, c - 1, rows, cols)
                    adb_swipe(start_x, start_y, end_x, end_y)
            else:
                c += 1

def input_solution_by_columns(grid):
    """Input solution iterating by columns with optimized swipe/tap logic"""
    rows = len(grid)
    cols = len(grid[0])
    
    for c in range(cols):
        r = 0
        while r < rows:
            if grid[r][c] == 1:
                start_row = r
                while r < rows and grid[r][c] == 1:
                    r += 1
                length = r - start_row
                
                start_x, start_y = get_cell_center(start_row, c, rows, cols)
                
                if length == 1:
                    # Single cell - tap
                    adb_tap(start_x, start_y)
                elif length <= 4:
                    # Short sequences (2-4 cells) - tap each individually
                    for row in range(start_row, r):
                        cell_x, cell_y = get_cell_center(row, c, rows, cols)
                        adb_tap(cell_x, cell_y)
                else:
                    # Long sequences (5+ cells) - swipe
                    end_x, end_y = get_cell_center(r - 1, c, rows, cols)
                    adb_swipe(start_x, start_y, end_x, end_y)
            else:
                r += 1

def input_solution(grid):
    """
    Input the solution to the device.
    Automatically chooses the most efficient direction (rows vs columns)
    and optimizes swipe vs tap based on sequence length.
    """
    if not grid:
        print("No solution to input.")
        return

    rows = len(grid)
    cols = len(grid[0])
    
    # Analyze grid to choose optimal strategy
    direction, chosen_ops, other_ops = analyze_grid_efficiency(grid)
    
    print(f"Inputting {rows}x{cols} solution...")
    print(f"Analysis: {direction} iteration chosen")
    print(f"  {direction}: {chosen_ops['taps']} taps, {chosen_ops['short_swipes']} short swipes, {chosen_ops['long_swipes']} long swipes (score: {chosen_ops['total_score']})")
    print(f"  Alternative would have: score {other_ops['total_score']}")

    # Tap 2 times to ensure the grid is active
    initial_x, initial_y = get_cell_center(0, 0, rows, cols)
    adb_tap(initial_x-20, initial_y-20)
    time.sleep(0.5)
    adb_tap(initial_x-20, initial_y-20)
    
    # Execute optimal strategy
    if direction == 'row':
        input_solution_by_rows(grid)
    else:
        input_solution_by_columns(grid)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test Nonogram Input")
    parser.add_argument('--test-cell', nargs=2, type=int, help='Test tapping a specific cell (row col)')
    parser.add_argument('--calibrate', action='store_true', help='Tap top-left and bottom-right cells to verify calibration')
    parser.add_argument('--solution', type=str, help='Path to solution JSON file')
    parser.add_argument('--analyze', type=str, help='Analyze solution strategy without executing (path to JSON)')
    
    args = parser.parse_args()

    if args.test_cell:
        r, c = args.test_cell
        # Default to 15x15 if just testing a single cell without context, or let user specify?
        # Assuming 15x15 for test/calibration if not specified
        rows, cols = 15, 15 
        x, y = get_cell_center(r, c, rows, cols)
        print(f"Testing tap at Row {r}, Col {c} -> ({x}, {y})")
        adb_tap(x, y)
    elif args.calibrate:
        rows, cols = 15, 15
        print("Tapping top left (0,0)")
        x, y = get_cell_center(0, 0, rows, cols)
        adb_tap(x, y)
        time.sleep(1)
        print(f"Tapping bottom right ({rows-1},{cols-1})")
        x, y = get_cell_center(rows-1, cols-1, rows, cols)
        adb_tap(x, y)
    elif args.analyze:
        try:
            with open(args.analyze, 'r') as f:
                grid = json.load(f)
            
            direction, chosen_ops, other_ops = analyze_grid_efficiency(grid)
            rows, cols = len(grid), len(grid[0])
            
            print(f"Grid Analysis for {rows}x{cols} solution:")
            print(f"  Row strategy: {other_ops['taps']} taps + {other_ops['short_swipes']} short swipes + {other_ops['long_swipes']} long swipes = {other_ops['total_score']} score")
            print(f"  Col strategy: {chosen_ops['taps']} taps + {chosen_ops['short_swipes']} short swipes + {chosen_ops['long_swipes']} long swipes = {chosen_ops['total_score']} score") 
            print(f"  Optimal: {direction} iteration (saves {abs(chosen_ops['total_score'] - other_ops['total_score'])} operations)")
            
            # Show efficiency gain
            if chosen_ops['total_score'] < other_ops['total_score']:
                improvement = (other_ops['total_score'] - chosen_ops['total_score']) / other_ops['total_score'] * 100
                print(f"  Efficiency gain: {improvement:.1f}% faster")
            
        except Exception as e:
            print(f"Error analyzing solution: {e}")
    elif args.solution:
        try:
            with open(args.solution, 'r') as f:
                grid = json.load(f)
            input_solution(grid)
        except Exception as e:
            print(f"Error loading solution: {e}")
    else:
        print("Use --test-cell r c, --calibrate, --analyze file.json, or --solution file.json")

