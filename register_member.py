"""
Member Registration Tool
Register new members by providing their photo
"""
import argparse
import os
import sys
from member_database import MemberDatabase
import config


def main():
    """Main registration function"""
    parser = argparse.ArgumentParser(
        description='Register a new member for face recognition',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Register from image file
  python register_member.py --name "John Doe" --image photos/john.jpg
  
  # Register from image file (short form)
  python register_member.py -n "Jane Smith" -i photos/jane.jpg
        """
    )
    
    parser.add_argument('-n', '--name', 
                       required=True,
                       help='Name of the member to register')
    
    parser.add_argument('-i', '--image',
                       required=True,
                       help='Path to the member\'s photo')
    
    args = parser.parse_args()
    
    # Validate inputs
    if not args.name.strip():
        print("✗ Error: Name cannot be empty")
        return 1
    
    if not os.path.exists(args.image):
        print(f"✗ Error: Image file not found: {args.image}")
        return 1
    
    # Print header
    print("=" * 60)
    print("Member Registration")
    print("=" * 60)
    print(f"Name: {args.name}")
    print(f"Image: {args.image}")
    print("-" * 60)
    
    # Initialize database
    print("\nInitializing database...")
    database = MemberDatabase()
    
    # Register the member
    print(f"\nProcessing image and generating face encoding...")
    success, message = database.register_member(args.name, args.image)
    
    print("\n" + message)
    
    if success:
        print(f"\nTotal registered members: {database.get_member_count()}")
        print("\n" + "=" * 60)
        print("Registration Complete!")
        print("=" * 60)
        print("\nThe member has been added to the recognition system.")
        print("You can now run 'python main.py' to start face recognition.")
        return 0
    else:
        print("\n" + "=" * 60)
        print("Registration Failed")
        print("=" * 60)
        print("\nPlease check the error message above and try again.")
        print("\nTips:")
        print("- Ensure the image contains exactly one face")
        print("- Use a clear, well-lit photo")
        print("- Face should be clearly visible (not obscured)")
        return 1


if __name__ == "__main__":
    sys.exit(main())
