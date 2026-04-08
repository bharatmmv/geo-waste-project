// Global variables for map and marker
let map;
let marker;

// Initialize when DOM is ready
document.addEventListener("DOMContentLoaded", () => {
    // Center map somewhere initially (e.g., center of the world)
    map = L.map('map').setView([20.0, 0.0], 2);

    // Add OpenStreetMap tiles
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
        attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
    }).addTo(map);

    // Auto-detect user location on load
    detectCurrentLocation(true);
});

// UI Elements
const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('imageInput');
const imagePreview = document.getElementById('imagePreview');
const uploadContent = document.querySelector('.upload-content');
const loading = document.getElementById('loading');
const resultCard = document.getElementById('result-card');

// Drag and drop events
dropZone.addEventListener('click', () => fileInput.click());

dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('drag-over');
});

dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('drag-over');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    if (e.dataTransfer.files.length) {
        fileInput.files = e.dataTransfer.files;
        handleFileUpload();
    }
});

fileInput.addEventListener('change', handleFileUpload);

function handleFileUpload() {
    const file = fileInput.files[0];
    if (!file) return;

    // Show Image Preview
    const reader = new FileReader();
    reader.onload = (e) => {
        imagePreview.src = e.target.result;
        imagePreview.classList.remove('hidden');
        uploadContent.classList.add('hidden');
    };
    reader.readAsDataURL(file);

    processImage(file);
}

// POST image to backend
async function processImage(file) {
    // Reset UI state
    resultCard.classList.add('hidden');
    loading.classList.remove('hidden');
    document.getElementById('pred-conf-bar').style.width = '0%';

    const formData = new FormData();
    formData.append("file", file);

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        const data = await response.json();
        
        loading.classList.add('hidden');
        showResult(data);
    } catch (error) {
        console.error("Error during prediction:", error);
        loading.classList.add('hidden');
        alert("Failed to process the image. Please try again or check the backend server.");
    }
}

// Render Results visually
function showResult(data) {
    resultCard.classList.remove('hidden');

    const labelEl = document.getElementById('pred-label');
    const labelStr = data.label || 'Unknown';
    labelEl.innerText = labelStr.toUpperCase();
    
    // Contextual badge coloring
    if (labelStr.toLowerCase().includes('plastic')) {
        labelEl.style.backgroundColor = 'var(--danger)'; 
    } else {
        labelEl.style.backgroundColor = 'var(--primary)'; 
    }

    // Set confidence
    const conf = (data.confidence * 100).toFixed(1);
    document.getElementById('pred-conf-text').innerText = `${conf}%`;
    
    // Trigger animated progress bar
    setTimeout(() => {
        document.getElementById('pred-conf-bar').style.width = `${conf}%`;
    }, 150);

    // Update map if GPS is provided
    if (data.gps && data.gps.latitude != null && data.gps.longitude != null) {
        updateMap(data.gps.latitude, data.gps.longitude);
        document.getElementById('manual-lat').value = data.gps.latitude;
        document.getElementById('manual-lng').value = data.gps.longitude;
    } else {
        document.getElementById('location-info').innerHTML = `
            <p style="color: #e67e22; font-weight: 500;">
                <i class="fa-solid fa-triangle-exclamation"></i> No GPS location embedded in image metadata.
            </p>
            <p style="font-size: 0.9rem; color: #666;">
                Use the manual coordinate inputs on the left to indicate where this was found.
            </p>
        `;
    }
}

// Current Location Auto Detection
function detectCurrentLocation(isAutoLoad = false) {
    const infoDiv = document.getElementById('location-info');
    const btn = document.getElementById('btn-current-loc');
    
    if (btn && !isAutoLoad) {
        btn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Locating...';
    }

    if (isAutoLoad) {
        infoDiv.innerHTML = '<p><i class="fa-solid fa-spinner fa-spin"></i> Auto-detecting your location...</p>';
    }

    if (!navigator.geolocation) {
        handleLocationError("Geolocation is not supported by your browser.", isAutoLoad);
        return;
    }

    navigator.geolocation.getCurrentPosition(
        (position) => {
            const lat = position.coords.latitude;
            const lng = position.coords.longitude;
            
            if (btn && !isAutoLoad) {
                btn.innerHTML = '<i class="fa-solid fa-location-arrow"></i> Use My Current Location';
            }

            updateMap(lat, lng, true);
        },
        (error) => {
            let msg = "Location access denied.";
            if (error.code === error.POSITION_UNAVAILABLE) msg = "Location information is unavailable.";
            if (error.code === error.TIMEOUT) msg = "The request to get user location timed out.";
            handleLocationError(msg, isAutoLoad);
        },
        { enableHighAccuracy: true, timeout: 10000, maximumAge: 0 }
    );
}

function handleLocationError(msg, isAutoLoad) {
    const infoDiv = document.getElementById('location-info');
    const btn = document.getElementById('btn-current-loc');
    
    if (btn && !isAutoLoad) {
        btn.innerHTML = '<i class="fa-solid fa-location-arrow"></i> Use My Current Location';
    }
    
    infoDiv.innerHTML = `
        <p style="color: #e74c3c; font-weight: 500;">
            <i class="fa-solid fa-circle-xmark"></i> ${msg}
        </p>
        <p style="font-size: 0.9rem; color: #666;">
            You can still use the app or enter coordinates manually.
        </p>
    `;
}

// Manual Coordinate Override feature
function updateMapManually() {
    const lat = parseFloat(document.getElementById('manual-lat').value);
    const lng = parseFloat(document.getElementById('manual-lng').value);

    if (!isNaN(lat) && !isNaN(lng)) {
        updateMap(lat, lng);
        // Scroll to map
        document.getElementById('map-section').scrollIntoView({ behavior: 'smooth' });
    } else {
        alert("Please enter valid numerical latitude and longitude.");
    }
}

// Map interactions and Marker updates
function updateMap(lat, lng, isUserLocation = false) {
    const target = [lat, lng];
    
    // Smooth animation to zoom and fly to loc
    map.flyTo(target, isUserLocation ? 14 : 16, {
        animate: true,
        duration: 2.0
    });

    if (marker) {
        marker.setLatLng(target);
    } else {
        // Create custom animated marker
        const markerColor = isUserLocation ? 'var(--accent)' : 'var(--danger)';
        const customIcon = L.divIcon({
            className: 'custom-div-icon',
            html: `<div class='bounce-marker-icon' style='color: ${markerColor}; font-size: 2.5rem;'><i class='fa-solid fa-location-dot'></i></div>`,
            iconSize: [30, 42],
            iconAnchor: [15, 42]
        });
        
        marker = L.marker(target, { icon: customIcon }).addTo(map);
    }

    const popupText = isUserLocation 
        ? `<b>You are here</b><br>Lat: ${lat.toFixed(5)}<br>Lng: ${lng.toFixed(5)}` 
        : `<b>Detected Location</b><br>Lat: ${lat.toFixed(5)}<br>Lng: ${lng.toFixed(5)}`;

    marker.bindPopup(popupText).openPopup();

    if (isUserLocation) {
        // Sync input fields just in case
        document.getElementById('manual-lat').value = lat.toFixed(5);
        document.getElementById('manual-lng').value = lng.toFixed(5);
    }

    // Trigger reverse GEO
    fetchLocationDetails(lat, lng, isUserLocation);
}

// Reverse Geocoding with OpenStreetMap Nominatim
async function fetchLocationDetails(lat, lng, isUserLocation = false) {
    const infoDiv = document.getElementById('location-info');
    infoDiv.innerHTML = '<p><i class="fa-solid fa-spinner fa-spin"></i> Retrieving location details from satellites...</p>';

    try {
        const response = await fetch(`https://nominatim.openstreetmap.org/reverse?format=json&lat=${lat}&lon=${lng}&zoom=18&addressdetails=1`);
        const data = await response.json();

        if (data && data.address) {
            const addr = data.address;
            infoDiv.style.opacity = 0;
            
            // Build the UI for details
            let html = "";
            if (isUserLocation) {
                html += `<div style="background: rgba(41, 128, 185, 0.1); padding: 8px 12px; border-radius: 5px; margin-bottom: 12px; border-left: 4px solid var(--accent); color: var(--accent);">
                    <strong><i class="fa-solid fa-street-view"></i> Your Current Position</strong>
                </div>`;
            }
            html += `<div style="margin-bottom: 12px;">
                <span style="font-size: 0.95rem; color: #555; background: #eaeded; padding: 4px 8px; border-radius: 4px; border: 1px solid #d5dbdb;"><b>Lat:</b> ${lat.toFixed(5)} | <b>Lng:</b> ${lng.toFixed(5)}</span>
            </div>`;
            
            let placeName = addr.amenity || addr.building || addr.village || addr.shop || addr.tourism || 'Local Area';
            
            html += `<p><strong><i class="fa-solid fa-building"></i> Place:</strong> ${placeName}</p>`;
            html += `<p><strong><i class="fa-solid fa-road"></i> Street:</strong> ${addr.road || addr.suburb || 'N/A'}</p>`;
            html += `<p><strong><i class="fa-solid fa-city"></i> City:</strong> ${addr.city || addr.town || addr.county || 'N/A'}</p>`;
            html += `<p><strong><i class="fa-solid fa-flag"></i> Country:</strong> ${addr.country || 'N/A'}</p>`;
            
            setTimeout(() => {
                infoDiv.innerHTML = html;
                infoDiv.style.transition = "opacity 0.5s ease";
                infoDiv.style.opacity = 1;
            }, 100);
        } else {
            infoDiv.innerHTML = '<p>Location details could not be resolved.</p>';
        }
    } catch (error) {
        console.error("Geocoding API failed:", error);
        infoDiv.innerHTML = '<p style="color:red;">Error fetching reverse geolocation data.</p>';
    }
}