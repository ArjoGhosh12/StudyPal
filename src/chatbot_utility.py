
import os

working_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(working_dir)


def get_chapter_list(selected_subject):
    subject_name = selected_subject.lower()

    chapters_dir = os.path.join(
        parent_dir, "data", "class12", subject_name
    )

    if not os.path.exists(chapters_dir):
        return []

    chapters_list = [
        os.path.splitext(x)[0]
        for x in os.listdir(chapters_dir)
        if x.lower().endswith(".pdf")
    ]

    # Sort numbered chapters first; sort other names alphabetically
    chapters_list.sort(
        key=lambda x: (
            0, int(x.split('.')[0])
        ) if x.split('.')[0].isdigit() else (
            1, x.lower()
        )
    )

    return chapters_list




# chapters_list = get_chapter_list("Biology")
# print(chapters_list)