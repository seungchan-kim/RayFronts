import rclpy
from rclpy.node import Node
from std_msgs.msg import String

class InputPublisher(Node):
    def __init__(self):
        super().__init__('input_publisher')
        self.publisher_ = self.create_publisher(String, '/input_prompt', 10)
        self.current_input = ""

    def set_input(self, new_input):
        self.current_input = new_input
        self.publisher_.publish(String(data=new_input))

    def clear_input(self):
        self.set_input("")

def main():
    rclpy.init()
    node = InputPublisher()

    try:
        while True:
            print("\n=== Input Publisher ===")
            print(f"Current input: '{node.current_input}'")
            print("1. Set new input")
            print("2. Clear input")
            print("3. Exit")
            choice = input("Choose option: ").strip()
            if choice == '1':
                new_input = input("Enter new input: ")
                node.set_input(new_input)
            elif choice == '2':
                node.clear_input()
                print("Input cleared.")
            elif choice == '3':
                break
            else:
                print("Invalid choice.")
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()

