from capture import collect_dataset
from recognize import recognize_and_mark_attendance
from train import train_model


def show_menu() -> None:
    """Simple CLI menu for attendance workflow."""
    while True:
        print("\n===== Smart Attendance Menu =====")
        print("1. Register new student")
        print("2. Train model")
        print("3. Start attendance")
        print("4. Exit")

        choice = input("Enter your choice (1-4): ").strip()

        if choice == "1":
            name = input("Enter student name: ").strip()
            if not name:
                print("Student name cannot be empty.")
                continue
            try:
                collect_dataset(name, target_samples=30)
            except Exception as exc:
                print(f"Error: {exc}")

        elif choice == "2":
            try:
                train_model()
            except Exception as exc:
                print(f"Error: {exc}")

        elif choice == "3":
            try:
                recognize_and_mark_attendance(confidence_threshold=70.0)
            except Exception as exc:
                print(f"Error: {exc}")

        elif choice == "4":
            print("Goodbye.")
            break

        else:
            print("Invalid choice. Please enter 1, 2, 3, or 4.")


if __name__ == "__main__":
    show_menu()
