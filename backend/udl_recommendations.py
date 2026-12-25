
def get_udl_recommendations(
    faces=None,
    attention_percentage=None,
    emotion=None,
    status=None,
    class_attention=None
):
    recommendations = []

    faces = faces or []

    # Get the most common detected emotion and status
    if faces:
        emotions = [
            str(face.get("emotion", "")).lower()
            for face in faces
            if face.get("emotion")
        ]

        statuses = [
            str(face.get("attention_status", "")).lower()
            for face in faces
            if face.get("attention_status")
        ]

        if emotions:
            emotion = max(set(emotions), key=emotions.count)

        if statuses:
            status = max(set(statuses), key=statuses.count)

    # Use the supplied class attention percentage
    if attention_percentage is not None:
        class_attention = attention_percentage

    # Multiple Means of Representation
    if emotion in ["sad", "angry", "fear"]:
        recommendations.append({
            "principle": "Multiple Means of Representation",
            "title": "Use Visual Learning Materials",
            "message": (
                "Some emotional signals were detected. "
                "Consider using different ways to explain the topic."
            ),
            "suggestions": [
                "Use diagrams and flowcharts.",
                "Explain concepts using real-world examples.",
                "Provide a short written summary."
            ]
        })

    # Multiple Means of Engagement
    if status == "drowsy" or (
        class_attention is not None and class_attention < 60
    ):
        recommendations.append({
            "principle": "Multiple Means of Engagement",
            "title": "Increase Classroom Engagement",
            "message": (
                "Consider changing the learning activity "
                "to encourage student participation."
            ),
            "suggestions": [
                "Conduct a short interactive quiz.",
                "Start a question-and-answer session.",
                "Include a short stretch break."
            ]
        })

    # Multiple Means of Action and Expression
    if status == "distracted":
        recommendations.append({
            "principle": "Multiple Means of Action and Expression",
            "title": "Provide Different Participation Methods",
            "message": (
                "Give students different ways to participate "
                "and demonstrate their understanding."
            ),
            "suggestions": [
                "Allow students to write their answers.",
                "Encourage verbal participation.",
                "Include group activities."
            ]
        })

    return recommendations
