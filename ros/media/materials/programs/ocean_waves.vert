/* ocean_waves.vert — Gerstner wave vertex shader
   OGRE 1.9 / Gazebo 11, GLSL 1.20 compatible
*/
#version 120

uniform mat4  worldViewProj;
uniform float time;

varying vec2  vTexCoord0;   /* slow scroll layer */
varying vec2  vTexCoord1;   /* fast scroll layer */
varying vec3  vNormal;
varying float vFoam;
varying float vDepth;

/* One Gerstner wave: returns height displacement */
float wave(vec2 pos, vec2 dir, float wavelength, float amplitude, float speed) {
    float k     = 6.28318 / wavelength;
    float phase = k * dot(normalize(dir), pos) - speed * time;
    return amplitude * sin(phase);
}

void main() {
    vec4  vert = gl_Vertex;
    vec2  pos  = vert.xy;

    /* --- Superposition of 5 waves --- */
    float z = 0.0;
    z += wave(pos, vec2( 0.80,  0.50), 18.0, 0.30, 3.5);
    z += wave(pos, vec2( 0.40, -0.90), 12.0, 0.18, 3.0);
    z += wave(pos, vec2(-0.60,  0.70),  7.0, 0.10, 4.2);
    z += wave(pos, vec2( 0.90, -0.20),  4.5, 0.06, 5.0);
    z += wave(pos, vec2(-0.25, -0.80), 22.0, 0.22, 2.6);

    /* Approximate normals */
    float e  = 0.8;
    float zR = wave(pos+vec2(e,0), vec2(0.80,0.50),18.0,0.30,3.5)
             + wave(pos+vec2(e,0), vec2(0.40,-0.90),12.0,0.18,3.0);
    float zU = wave(pos+vec2(0,e), vec2(0.80,0.50),18.0,0.30,3.5)
             + wave(pos+vec2(0,e), vec2(0.40,-0.90),12.0,0.18,3.0);

    vec3 tx  = normalize(vec3(e,    0.0,  zR - z));
    vec3 ty  = normalize(vec3(0.0,  e,    zU - z));
    vNormal  = normalize(cross(tx, ty));

    /* Foam on wave crests */
    vFoam    = clamp((z - 0.30) * 3.0, 0.0, 1.0);
    vDepth   = z * 0.5 + 0.5;

    /* Two UV layers scrolling in different directions */
    float spd0 = time * 0.012,  spd1 = time * 0.020;
    vTexCoord0 = gl_MultiTexCoord0.xy + vec2( spd0,  spd0 * 0.6);
    vTexCoord1 = gl_MultiTexCoord0.xy + vec2(-spd1 * 0.7, spd1);

    vert.z      = z;
    gl_Position = worldViewProj * vert;
}
