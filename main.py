"""
Main entry point for solving the 15x15 nonogram puzzle
Loads clues from parse_clues.py, solves the puzzle, and displays/saves the solution
"""
import optparse
import time

from interact import reset, next
from parse_clues import NonogramOCR
from nonogram import SimpleNonogramSolver
from input import input_solution
import subprocess

test_row_clues = [
        [1,1], [3,1], [5,1], [4,2], [5,4],
        [4,3], [4,3], [1,4,2], [2,7], [3,6], [5,5],
        [6,4], [7,2], [8,2,1], [8,3]
    ]
test_col_clues = [
    [1,8], [2,7], [2,6], [3,5], [3,5],
    [4,4], [4,3], [4,2], [5], [4],
    [5], [1,6], [15], [9,1], [3,3,2]
]

def main(options, debug=False):
    print("=== SOLVING 20x20 NONOGRAM ===")
    
    # Create solver
    solver = SimpleNonogramSolver(20)

    # Generate image with adb
    subprocess.run(['adb', 'exec-out', 'screencap', '-p'], stdout=open('screen.png', 'wb'))
    
    # Load clues
    ocr = NonogramOCR(debug=debug)
    row_clues, col_clues = ocr.run()
    """if row_clues != test_row_clues:
        print("Row Clues Mismatch!")
        print(f"Extracted: {row_clues}")
        print(f"Expected:  {test_row_clues}")
        for i, (got, expected) in enumerate(zip(row_clues, test_row_clues)):
            if got != expected:
                print(f"Mismatch at row {i}: got {got}, expected {expected}")
        assert row_clues == test_row_clues

    if col_clues != test_col_clues:
        print("Column Clues Mismatch!")
        print(f"Extracted: {col_clues}")
        print(f"Expected:  {test_col_clues}")
        for i, (got, expected) in enumerate(zip(col_clues, test_col_clues)):
            if got != expected:
                print(f"Mismatch at col {i}: got {got}, expected {expected}")
        assert col_clues == test_col_clues"""
    
    solver.preset_clues(row_clues, col_clues)
    # Solve the puzzle
    print("\nSolving the nonogram...")
    solution = solver.solve()

    if solution:
        solver.display_solution(solution)
        solver.save_solution_image(solution)
        
        # Check if fully solved
        unsolved_cells = sum(1 for row in solution for cell in row if cell == -1)
        if unsolved_cells > 0:
            print(f"\nWarning: {unsolved_cells} cells could not be determined uniquely")
            # wait for user input before proceeding
        else:
            print("\nPuzzle solved completely!")
            
            # Save solution for input script
            import json
            with open('solution.json', 'w') as f:
                json.dump(solution, f)
            print("Solution saved to 'solution.json'")
            
            print("\nTo input the solution to the device, run:")
            print("python input.py --solution solution.json")
            
        # For convenience, ask if we should input now
        input_solution(solution)
        i = 0
        while options.loop and not next() and i < 5:  # Try clicking next up to 5 times
              # Wait a moment before checking for next button
            if unsolved_cells == 0:
                reset()
                time.sleep(1)  # Wait a moment after reset
                input_solution(solution)
            else:
                input("Press Enter to continue and attempt to input the solution...")
            i+=1
            
    else:
        print("Failed to solve the puzzle")

if __name__ == "__main__":
    infinite_loop = optparse.OptionParser()
    infinite_loop.add_option('--loop', action='store_true', dest='loop', default=False, help='Run the solver in an infinite loop')
    infinite_loop.add_option('--debug', action='store_true', dest='debug', default=False, help='Enable debug mode with more verbose output')
    options, _ = infinite_loop.parse_args()
    main(options, debug=options.debug)
    while options.loop :
        time.sleep(1)  # Wait a moment before starting the next iteration
        main(options, debug=options.debug)