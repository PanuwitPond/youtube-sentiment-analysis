const apiKey = prompt('โปรดกรอก YouTube API Key:');

document.getElementById('fetchCommentsButton').addEventListener('click', fetchComments);

let comments = [];
let sentiments = []; 
let currentPage = 0;
const commentsPerPage = 10;

function extractVideoId(url) {
    const regex = /(?:https?:\/\/)?(?:www\.)?(?:youtube\.com\/(?:v\/|embed\/|watch\?v=)|youtu\.be\/)([a-zA-Z0-9_-]{11})/;
    const match = url.match(regex);
    return match ? match[1] : null;
}

async function fetchComments() {
    const urlInput = document.getElementById('videoIdInput').value;
    const videoId = extractVideoId(urlInput) || urlInput; 

    if (!videoId) {
        alert('กรุณากรอกลิงก์หรือ ID ของวิดีโอที่ถูกต้อง');
        return;
    }

    const videoContainer = document.getElementById('videoContainer');
    videoContainer.innerHTML = `<iframe width="800" height="500" src="https://www.youtube.com/embed/${videoId}" 
    frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" allowfullscreen></iframe>`;

    const url = `https://www.googleapis.com/youtube/v3/commentThreads?part=snippet&videoId=${videoId}&key=${apiKey}&maxResults=50`;

    try {
        const response = await fetch(url);
        const data = await response.json();

        if (data.items.length === 0) {
            document.getElementById('comments').innerHTML = '<p>ไม่มีความคิดเห็นสำหรับวิดีโอนี้</p>';
            return;
        }

        comments = data.items.map(item => item.snippet.topLevelComment.snippet.textDisplay);
        sentiments = await Promise.all(comments.map(comment => analyzeSentiment(comment)));
        displayComments(currentPage);

    } catch (error) {
        console.error('Error fetching comments:', error);
        document.getElementById('comments').innerHTML = '<p>เกิดข้อผิดพลาดในการดึงความคิดเห็น</p>';
    }
}

function displayComments(page) {
    const commentsContainer = document.getElementById('comments');
    commentsContainer.innerHTML = '';

    const startIndex = page * commentsPerPage;
    const endIndex = Math.min(startIndex + commentsPerPage, comments.length);
    
    if (startIndex >= comments.length) {
        commentsContainer.innerHTML = '<p>ไม่มีความคิดเห็นสำหรับวิดีโอนี้</p>';
        return;
    }

    for (let i = startIndex; i < endIndex; i++) {
        const commentDiv = document.createElement('div');
        commentDiv.className = 'comment-container mb-4 p-3 border rounded';
        
        const commentElement = document.createElement('p');
        commentElement.className = 'mb-2';
        commentElement.textContent = `ความคิดเห็น: ${comments[i]}`;
        
        const sentimentElement = document.createElement('p');
        sentimentElement.className = 'mb-0';
        
        // แยกผลการวิเคราะห์จาก string
        const sentimentText = sentiments[i];
        let subtask1 = 'ไม่สามารถวิเคราะห์ได้';
        let subtask2 = 'ไม่สามารถวิเคราะห์ได้';
        
        try {
            const parts = sentimentText.split(',');
            subtask1 = parts[0].split(':')[1].trim();
            subtask2 = parts[1].split(':')[1].trim();
            
            // จัดการกับค่า None
            if (subtask1 === 'None') subtask1 = 'ไม่ระบุ';
            if (subtask2 === 'None') subtask2 = 'ไม่ระบุ';
        } catch (e) {
            console.error('Error parsing sentiment:', e);
        }
        
        sentimentElement.innerHTML = `
            <strong>การวิเคราะห์:</strong><br>
            ประเภท 1: ${subtask1}<br>
            ประเภท 2: ${subtask2}
        `;
        
        commentDiv.appendChild(commentElement);
        commentDiv.appendChild(sentimentElement);
        commentsContainer.appendChild(commentDiv);
    }

    createNavigationButtons(page);
}

function createNavigationButtons(page) {
    const commentsContainer = document.getElementById('comments');

    if (page > 0) {
        const prevButton = document.createElement('button');
        prevButton.textContent = 'ก่อนหน้า';
        prevButton.className = 'btn btn-secondary me-2';
        prevButton.onclick = () => {
            currentPage--;
            displayComments(currentPage);
        };
        commentsContainer.appendChild(prevButton);
    }

    if ((page + 1) * commentsPerPage < comments.length) {
        const nextButton = document.createElement('button');
        nextButton.textContent = 'ถัดไป';
        nextButton.className = 'btn btn-primary';
        nextButton.onclick = () => {
            currentPage++;
            displayComments(currentPage);
        };
        commentsContainer.appendChild(nextButton);
    }
}

async function analyzeSentiment(text) {
    try {
        const response = await fetch('http://localhost:5000/analyze_sentiment', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ text: text })
        });
        
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        
        const data = await response.json();
        
        // Check if we got valid sentiment data
        if (data.sentiment) {
            const subtask1 = data.sentiment.subtask1 || 'ไม่สามารถวิเคราะห์ได้';
            const subtask2 = data.sentiment.subtask2 || 'ไม่สามารถวิเคราะห์ได้';
            return `Subtask1: ${subtask1}, Subtask2: ${subtask2}`;
        } else {
            return 'ไม่สามารถวิเคราะห์ความคิดเห็นได้';
        }
    } catch (error) {
        console.error('Error analyzing sentiment:', error);
        return 'เกิดข้อผิดพลาดในการวิเคราะห์';
    }
}