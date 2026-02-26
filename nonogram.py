#!/usr/bin/env python3
"""
Simple Nonogram Solver Test - 15x15 Grid
Input row and column clues manually to solve a nonogram puzzle
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List

class SimpleNonogramSolver:
    def __init__(self, size: int = 15):
        self.size = size
        self.row_clues = []
        self.col_clues = []


    def preset_clues(self, row_clues: List[List[int]], col_clues: List[List[int]]):
        """Set clues programmatically for testing"""
        self.row_clues = row_clues
        self.col_clues = col_clues
        
    def get_possible_arrangements(self, length: int, clues: List[int]) -> List[List[int]]:
        """Generate all possible arrangements for a line given its clues"""
        if not clues:
            return [[0] * length]
            
        arrangements = []
        
        def backtrack(pos, clue_idx, current):
            if clue_idx == len(clues):
                # Fill remaining with empty cells
                arrangements.append(current + [0] * (length - len(current)))
                return
                
            clue = clues[clue_idx]
            min_space_needed = sum(clues[clue_idx+1:]) + len(clues) - clue_idx - 1
            
            # Try different starting positions for this clue
            for start in range(pos, length - clue - min_space_needed + 1):
                new_current = current + [0] * (start - pos) + [1] * clue
                if clue_idx < len(clues) - 1:
                    new_current.append(0)  # At least one empty cell between clues
                    backtrack(len(new_current), clue_idx + 1, new_current)
                else:
                    backtrack(len(new_current), clue_idx + 1, new_current)
                    
        backtrack(0, 0, [])
        return arrangements
    
    def solve(self) -> List[List[int]]:
        """Solve the nonogram puzzle using constraint satisfaction"""
        if not self.row_clues or not self.col_clues:
            print("Error: No clues provided. Use input_clues() or preset_clues() first.")
            return None
            
        print("Solving nonogram...")
        
        # Initialize grid with unknown cells (-1 = unknown, 0 = empty, 1 = filled)
        grid = [[-1 for _ in range(self.size)] for _ in range(self.size)]
        
        # Iteratively apply constraints
        changed = True
        iterations = 0
        max_iterations = 1000
        
        while changed and iterations < max_iterations:
            changed = False
            iterations += 1
            
            if iterations % 50 == 0:
                print(f"Iteration {iterations}...")
            
            # Process rows
            for r in range(self.size):
                possible = self.get_possible_arrangements(self.size, self.row_clues[r])
                # Filter arrangements that are consistent with current grid
                valid_arrangements = []
                for arr in possible:
                    valid = True
                    for c in range(self.size):
                        if grid[r][c] != -1 and grid[r][c] != arr[c]:
                            valid = False
                            break
                    if valid:
                        valid_arrangements.append(arr)
                
                # Update cells that have the same value in all valid arrangements
                for c in range(self.size):
                    if valid_arrangements:
                        values = [arr[c] for arr in valid_arrangements]
                        if all(v == values[0] for v in values) and grid[r][c] != values[0]:
                            grid[r][c] = values[0]
                            changed = True
            
            # Process columns
            for c in range(self.size):
                col_values = [grid[r][c] for r in range(self.size)]
                possible = self.get_possible_arrangements(self.size, self.col_clues[c])
                # Filter arrangements that are consistent with current grid
                valid_arrangements = []
                for arr in possible:
                    valid = True
                    for r in range(self.size):
                        if col_values[r] != -1 and col_values[r] != arr[r]:
                            valid = False
                            break
                    if valid:
                        valid_arrangements.append(arr)
                
                # Update cells that have the same value in all valid arrangements
                for r in range(self.size):
                    if valid_arrangements:
                        values = [arr[r] for arr in valid_arrangements]
                        if all(v == values[0] for v in values) and grid[r][c] != values[0]:
                            grid[r][c] = values[0]
                            changed = True
        
        print(f"Solved in {iterations} iterations")
        return grid
        
    def display_solution(self, grid):
        """Display the solution in text format"""
        if not grid:
            print("No solution found")
            return
            
        print("\nNonogram Solution:")
        print("  " + "".join([f"{i%10}" for i in range(1, self.size+1)]))
        for i, row in enumerate(grid):
            line = f"{i+1:2d}"
            for cell in row:
                if cell == 1:
                    line += "█"
                elif cell == 0:
                    line += "·"
                else:
                    line += "?"
            print(line)
            
    def save_solution_image(self, grid, output_path="solution_15x15.png"):
        """Save the solution as an image"""
        if not grid:
            print("No solution to save")
            return
            
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Create image array
        img_array = np.zeros((self.size, self.size))
        for r in range(self.size):
            for c in range(self.size):
                if grid[r][c] == 1:
                    img_array[r][c] = 1
                    
        ax.imshow(img_array, cmap='gray_r', interpolation='nearest')
        ax.set_xticks(range(self.size))
        ax.set_yticks(range(self.size))
        ax.set_xticklabels(range(1, self.size+1))
        ax.set_yticklabels(range(1, self.size+1))
        ax.grid(True, color='gray', linewidth=0.5)
        ax.set_title(f"{self.size}x{self.size} Nonogram Solution")
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Solution saved to {output_path}")
        
    def print_clues_summary(self):
        """Print a summary of the current clues"""
        print(f"\n=== {self.size}x{self.size} Nonogram Clues ===")
        print("\nRow clues:")
        for i, clues in enumerate(self.row_clues):
            if clues:
                print(f"Row {i+1:2d}: {' '.join(map(str, clues))}")
            else:
                print(f"Row {i+1:2d}: (empty)")
                
        print("\nColumn clues:")
        for i, clues in enumerate(self.col_clues):
            if clues:
                print(f"Col {i+1:2d}: {' '.join(map(str, clues))}")
            else:
                print(f"Col {i+1:2d}: (empty)")

def main():
    """Interactive main function"""
    solver = SimpleNonogramSolver(15)
    
    print("=== 15x15 Nonogram Solver Test ===")
    
    # Simple test pattern - creates a diamond shape
    row_clues = [
        [1,1], [3,1], [5,1], [4,2], [5,4],
        [4,3], [4,3], [1,4,2], [2,7], [3,6], [5,5],
        [6,4], [7,2], [8,2,1], [8,3]
    ]
    col_clues = [
        [1,8], [2,7], [2,6], [3,5], [3,5],
        [4,4], [4,3], [4,2], [5], [4],
        [5], [1,6], [15], [9,1], [3,3,2]
    ]
    solver.preset_clues(row_clues, col_clues)
    
    solver.print_clues_summary()
    
    # Solve the puzzle
    solution = solver.solve()
    
    if solution:
        solver.display_solution(solution)
        solver.save_solution_image(solution)
        
        # Check if fully solved
        unsolved_cells = sum(1 for row in solution for cell in row if cell == -1)
        if unsolved_cells > 0:
            print(f"\nWarning: {unsolved_cells} cells could not be determined uniquely")
        else:
            print("\nPuzzle solved completely!")
    else:
        print("Failed to solve the puzzle")

if __name__ == "__main__":
    main()