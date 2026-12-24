"""Local, video-informed scene geometry. All dimensions remain estimates.

The wrist shield is actual opaque geometry, without collision or image masks.
Background proxies never provide observations or controls to the policy.
"""
from pathlib import Path
import numpy as np
from pxr import Usd, UsdGeom, UsdShade, UsdLux, Sdf, Gf


class VisualFidelity:
    def __init__(self, stage, cfg, assets):
        self.stage, self.cfg = stage, cfg
        self.root = '/World/VideoAppearance'
        UsdGeom.Xform.Define(stage, self.root)
        self.materials = {}
        self.material('mat_green', [.014, .205, .135], .89)
        self.material('offwhite', [.73, .74, .71], .88)
        self.material('aluminum', [.46, .48, .49], .38, .65)
        self.material('rubber', [.012, .014, .015], .9)
        vf=cfg['visual_fidelity']
        self.material('fixture_face',vf.get('fixture_face_color_linear',[.012,.014,.015]),vf.get('fixture_face_roughness',.9))
        self.material('fixture_bore',vf.get('fixture_bore_color_linear',[.012,.014,.015]),vf.get('fixture_bore_roughness',.9))
        self.material('fabric', [.012, .015, .019], .98)
        self.material('floor', [.40, .41, .40], .91)
        self.material('wall', [.65, .66, .64], .93)
        self.material('cable', [.008, .009, .011], .68)
        self.material('white_housing',[.76,.77,.75],.96)
        # A small diffuse fill approximates unresolved room bounce in real-time
        # rendering. It is an appearance setting, not a measured light source.
        UsdShade.Shader(stage.GetPrimAtPath(self.root+'/Looks/white_housing/Surface')).CreateInput('emissiveColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.035,.035,.035))
        self.material('light_panel',[.9,.92,.95],.9)
        UsdShade.Shader(stage.GetPrimAtPath(self.root+'/Looks/light_panel/Surface')).CreateInput('emissiveColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(4.,4.1,4.3))
        self.robot_palette_overrides = []
        # Manufacturer asset uses green shells; the recorded workstation is yellow.
        # Author session-level shader values without editing the referenced asset.
        for _ in range(30):
            instances=[p for p in Usd.PrimRange(stage.GetPrimAtPath('/World/reBotArm'),Usd.TraverseInstanceProxies()) if p.IsInstance() and not p.IsInstanceProxy()]
            if not instances:break
            for prim in instances:prim.SetInstanceable(False)
        for prim in list(stage.Traverse()):
            if prim.IsA(UsdShade.Shader) and str(prim.GetPath()).startswith('/World/reBotArm'):
                shader=UsdShade.Shader(prim)
                inp=shader.GetInput('diffuseColor')
                if inp and inp.Get() is not None and np.allclose(inp.Get(),[.278,.616,.298],atol=.001):
                    color=(.73,.74,.71) if 'pla7_green' in str(prim.GetPath()) else (.68,.78,.008)
                    inp.Set(Gf.Vec3f(*color)); self.robot_palette_overrides.append(str(prim.GetPath()))
        self.bind('/World/Table', 'mat_green')
        self.bind('/World/Floor', 'floor')
        self.bind('/World/FixtureSupport', 'offwhite')
        self.bind('/World/CableVisualSkin', 'cable')
        tube=UsdGeom.Mesh(stage.GetPrimAtPath('/World/HorizontalFixture/Tube'))
        self.bind(str(tube.GetPath()), 'rubber')
        # Preserve the single watertight collision mesh; visual face subsets give
        # the shell brushed metal and the front/inner bore a dark finish.
        for name,indices,material in [
            ('MetalBody',[4*i+j for i in range(48) for j in [0,3]],'aluminum'),
            ('DarkFront',[4*i+2 for i in range(48)],'fixture_face'),
            ('DarkBore',[4*i+1 for i in range(48)],'fixture_bore')]:
            subset=UsdGeom.Subset.CreateGeomSubset(tube,name,UsdGeom.Tokens.face,indices,'materialBind')
            self.bind(str(subset.GetPath()),material)
        # UV mapped top surface, with printed markings at their physical locations.
        b = cfg['board']; x, y = b['center_xy_m']; sx, sy = b['size_xy_m']; z = b['thickness_m'] + .000015
        mesh = UsdGeom.Mesh.Define(stage, self.root + '/PrintedMat')
        mesh.CreatePointsAttr([Gf.Vec3f(x-sx/2,y-sy/2,z), Gf.Vec3f(x+sx/2,y-sy/2,z),
                               Gf.Vec3f(x+sx/2,y+sy/2,z), Gf.Vec3f(x-sx/2,y+sy/2,z)])
        mesh.CreateFaceVertexCountsAttr([4]); mesh.CreateFaceVertexIndicesAttr([0,1,2,3]); mesh.CreateSubdivisionSchemeAttr('none')
        uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        uv.Set([(0,0),(1,0),(1,1),(0,1)])
        self.material('printed_mat', [.82,.82,.79], .94, texture=Path(assets)/'printed_mat_v4.png')
        self.bind(str(mesh.GetPath()), 'printed_mat')
        for i in range(12):
            prim = stage.GetPrimAtPath(f'/World/MatMark{i}')
            if prim: UsdGeom.Imageable(prim).MakeInvisible()
        self.lighting()
        self.lab()
        self.shield()

    def material(self, name, color, roughness, metallic=0., texture=None):
        path = self.root + '/Looks/' + name
        mat = UsdShade.Material.Define(self.stage, path)
        sh = UsdShade.Shader.Define(self.stage, path+'/Surface'); sh.CreateIdAttr('UsdPreviewSurface')
        sh.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        sh.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(roughness)
        sh.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(metallic)
        if texture:
            tex = UsdShade.Shader.Define(self.stage, path+'/Texture'); tex.CreateIdAttr('UsdUVTexture')
            tex.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture).replace('\\','/')))
            tex.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
            uv = UsdShade.Shader.Define(self.stage, path+'/UV'); uv.CreateIdAttr('UsdPrimvarReader_float2')
            uv.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
            tex.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), 'result')
            sh.GetInput('diffuseColor').ConnectToSource(tex.ConnectableAPI(), 'rgb')
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), 'surface')
        self.materials[name] = mat
        return mat

    def bind(self, path, name):
        prim = self.stage.GetPrimAtPath(path)
        if prim: UsdShade.MaterialBindingAPI.Apply(prim).Bind(self.materials[name])

    def box(self, name, center, size, material, rotation=None):
        c = UsdGeom.Cube.Define(self.stage, self.root+'/'+name); c.CreateSizeAttr(1.)
        c.AddTranslateOp().Set(Gf.Vec3d(*map(float,center)))
        if rotation is not None: c.AddRotateXYZOp().Set(Gf.Vec3f(*rotation))
        c.AddScaleOp().Set(Gf.Vec3d(*map(float,size))); self.bind(str(c.GetPath()), material)
        return c

    def cylinder(self, name, center, radius, height, material, axis='Z'):
        c = UsdGeom.Cylinder.Define(self.stage, self.root+'/'+name)
        c.CreateRadiusAttr(radius); c.CreateHeightAttr(height); c.CreateAxisAttr(axis)
        c.AddTranslateOp().Set(Gf.Vec3d(*center)); self.bind(str(c.GetPath()), material)
        return c

    def curve(self, name, points, width, material):
        c = UsdGeom.BasisCurves.Define(self.stage, self.root+'/'+name)
        c.CreateTypeAttr('linear'); c.CreatePointsAttr([Gf.Vec3f(*map(float,p)) for p in points]); c.CreateCurveVertexCountsAttr([len(points)])
        c.CreateWidthsAttr([width]); c.SetWidthsInterpolation('constant'); self.bind(str(c.GetPath()), material)
        return c

    def lighting(self):
        # Broad ceiling panels reduce the previous outdoor-like hard shadows.
        for path in ['/World/DistantLight', '/World/DomeLight']:
            prim = self.stage.GetPrimAtPath(path)
            if prim: prim.GetAttribute('inputs:intensity').Set(0. if 'Distant' in path else 110.)
        lighting=self.cfg['visual_fidelity']
        primary=[{'xy_m':xy,'intensity':lighting.get('ceiling_intensity',25000.)} for xy in [[-.4,-.7],[.55,-.65],[.1,.65],[1.1,.5]]]
        self.ceiling_lights=primary+lighting.get('additional_ceiling_lights',[])
        for i, settings in enumerate(self.ceiling_lights):
            x,y=settings['xy_m']
            light = UsdLux.RectLight.Define(self.stage, self.root+f'/CeilingLight{i}')
            light.CreateWidthAttr(.6); light.CreateHeightAttr(.6); light.CreateIntensityAttr(settings['intensity'])
            light.CreateColorAttr(Gf.Vec3f(.96,.98,1.))
            light.AddTranslateOp().Set(Gf.Vec3d(x,y,1.8))
            self.box(f'VisibleLightPanel{i}',[x,y,1.804],[.58,.58,.003],'light_panel')
        self.box('Ceiling',[.4,0,1.84],[8,8,.035],'offwhite')
        # Real workstation reference has a tiled ceiling visible during home pose.
        for k in range(-6,8):
            self.box(f'CeilingGridX{k+6}',[k*.6,0,1.817],[.005,8,.003],'aluminum')
            self.box(f'CeilingGridY{k+6}',[.4,k*.6,1.817],[8,.005,.003],'aluminum')

    def lab(self):
        # Decorative proxies only. No unmeasured obstacles enter the task physics.
        self.box('RearWall',[4.25,0,.75],[.035,8,2.2],'wall')
        self.box('SideWall',[.3,4,.75],[8,.035,2.2],'wall')
        self.box('RearBench',[1.25,-.25,-.01],[.65,2.4,.045],'mat_green')
        self.box('SideBench',[.25,.94,.01],[1.4,.5,.045],'mat_green')
        for i,x in enumerate([-.35,.85]):
            for j,y in enumerate([.75,1.12]):self.box(f'SideBenchLeg{i}_{j}',[x,y,-.35],[.03,.03,.70],'aluminum')
        self.box('BackBoard',[4.22,0,.82],[.02,1.5,.65],'rubber')
        self.box('BackBoardFrameTop',[4.20,0,1.16],[.025,1.55,.02],'aluminum')
        for i,y in enumerate([-.9,.45]):
            for j,x in enumerate([1.03,1.5]): self.box(f'BenchLeg{i}_{j}',[x,y,-.34],[.025,.025,.63],'aluminum')
        for i,x in enumerate([-.20,.94]):
            for j,y in enumerate([-.57,.38]): self.box(f'TableLeg{i}_{j}',[x,y,-.37],[.035,.035,.69],'aluminum')
        # Floor needs to be below the table rather than 6.5cm beneath its top.
        floor = self.stage.GetPrimAtPath('/World/Floor')
        floor.GetAttribute('xformOp:translate').Set(Gf.Vec3f(0,0,-.74))
        for k in range(-4,6):
            self.box(f'FloorLineX{k+4}',[k*.5,0,-.738],[.002,5,.0005],'aluminum')
            self.box(f'FloorLineY{k+4}',[.3,k*.5,-.738],[5,.002,.0005],'aluminum')
        self.cylinder('StoolSeat',[1.1,.35,-.23],.115,.035,'rubber')
        self.cylinder('StoolPost',[1.1,.35,-.48],.018,.46,'aluminum')
        # PSU visible at image right; vents and fan are geometry, not photos.
        center = np.array([.16,-.43,.045])
        self.box('PowerSupply',center,[.205,.105,.09],'aluminum')
        self.cylinder('FanGrille',center+[.035,0,.046],.032,.001,'rubber')
        self.cylinder('FanHub',center+[.035,0,.048],.009,.001,'aluminum')
        for i in range(3):
            theta=np.linspace(0,2*np.pi,49);r=.014+i*.007
            self.curve(f'FanGuardRing{i}',[center+[.035+r*np.cos(t),r*np.sin(t),.048] for t in theta],.001,'aluminum')
        for i in range(4):
            t=i*np.pi/2
            self.curve(f'FanGuardSpoke{i}',[center+[.035,.0,.049],center+[.035+.031*np.cos(t),.031*np.sin(t),.049]],.0012,'aluminum')
        for i in range(7): self.box(f'PSUVent{i}',center+[-.067+i*.011,0,.046],[.003,.07,.001],'rubber')
        self.box('TerminalBlock',center+[-.075,-.042,.05],[.045,.015,.008],'offwhite')
        for i in range(4): self.cylinder(f'Terminal{i}',center+[-.09+i*.01,-.042,.055],.002,.001,'aluminum')
        self.curve('PSUCable',[[.1,-.46,.10],[.06,-.48,.11],[-.08,-.45,.05],[-.12,-.25,.015],[.02,-.18,.015]],.004,'rubber')
        # Low-frequency black cloth silhouette observed at the right edge.
        cloth=UsdGeom.Mesh.Define(self.stage,self.root+'/BlackCloth');pts=[];faces=[];nx,ny=25,15
        for v in np.linspace(0,1,ny):
            for u in np.linspace(0,1,nx):
                x=.15+.88*u; y=-.56-.38*v+.018*np.sin(9*u)
                z=.035+.43*(.32+.68*v)*np.exp(-((x-.72)/.48)**2)+.012*np.sin(31*u+2*v)*np.sin(np.pi*u)
                pts.append(Gf.Vec3f(float(x),float(y),float(z)))
        for j in range(ny-1):
            for i in range(nx-1):
                k=j*nx+i;faces.extend([k,k+1,k+nx+1,k+nx])
        cloth.CreatePointsAttr(pts);cloth.CreateFaceVertexCountsAttr([4]*((nx-1)*(ny-1)));cloth.CreateFaceVertexIndicesAttr(faces)
        cloth.CreateSubdivisionSchemeAttr('catmullClark');cloth.CreateDoubleSidedAttr(True);self.bind(str(cloth.GetPath()),'fabric')
        if not self.cfg['visual_fidelity'].get('operator_cloth_enabled',True):
            self.stage.RemovePrim(cloth.GetPath())
        self.box('RearContainer',[.95,.65,.065],[.10,.09,.13],'rubber')

    def shield(self):
        c = self.cfg['visual_fidelity']['wrist_white_shield']
        cw = self.cfg['cameras']['wrist']
        boundary = np.asarray(c['lower_edge_pixels'], float)
        # Inverse equidistant fisheye (k=0 here): rays intersect a physical panel
        # in front of the lens. This is an appearance proxy, not measured CAD.
        assert not any(cw['distortion']), 'Shield ray fit must match camera distortion.'
        x = np.linspace(-80,1040,113)
        bottom = np.interp(x,boundary[:,0],boundary[:,1])
        pixels = np.vstack([np.column_stack([x,np.full(len(x),-120.)]), np.column_stack([x,bottom])])
        u = (pixels[:,0]-cw['cx_px'])/cw['fx_px']; v = (pixels[:,1]-cw['cy_px'])/cw['fy_px']
        theta = np.sqrt(u*u+v*v); phi=np.arctan2(v,u)
        # Constant ray distance keeps all points finite at the wide image edges.
        distance = c['distance_from_lens_m']
        self.shield_unit_points = np.column_stack([np.sin(theta)*np.cos(phi),-np.sin(theta)*np.sin(phi),np.cos(theta)])
        self.shield_camera_points = distance*self.shield_unit_points
        self.shield_mesh = UsdGeom.Mesh.Define(self.stage,self.root+'/WristWhiteShield')
        self.shield_mesh.CreatePointsAttr([Gf.Vec3f(*map(float,p)) for p in self.shield_camera_points])
        n=len(x); faces=[]
        for i in range(n-1): faces.extend([i,i+1,n+i+1,n+i])
        self.shield_mesh.CreateFaceVertexCountsAttr([4]*(n-1)); self.shield_mesh.CreateFaceVertexIndicesAttr(faces)
        self.shield_mesh.CreateSubdivisionSchemeAttr('none'); self.shield_mesh.CreateDoubleSidedAttr(True)
        self.bind(str(self.shield_mesh.GetPath()),'white_housing')

    def update(self, position, tool_rotation):
        cw=self.cfg['cameras']['wrist']; forward=np.array(cw['local_forward']); up=np.array(cw['local_up'])
        right=np.cross(forward,up); right/=np.linalg.norm(right); up=np.cross(right,forward)
        camera_rotation=np.column_stack([right,up,forward])
        local=np.asarray(cw['local_eye_m'])+self.shield_camera_points@camera_rotation.T
        world=position+local@tool_rotation.T
        self.shield_mesh.GetPointsAttr().Set([Gf.Vec3f(*map(float,p)) for p in world])

    def reset(self, params):
        # Frozen parameter hooks; collection can randomize bounded appearance later.
        appearance=params.get('appearance',{})
        if 'table_color_linear' in appearance:
            shader=UsdShade.Shader(self.stage.GetPrimAtPath(self.root+'/Looks/mat_green/Surface'))
            shader.GetInput('diffuseColor').Set(Gf.Vec3f(*appearance['table_color_linear']))

    def set_variant(self, settings):
        for i in range(4):
            UsdLux.RectLight(self.stage.GetPrimAtPath(self.root+f'/CeilingLight{i}')).GetIntensityAttr().Set(settings['ceiling_intensity'])
        self.shield_camera_points=settings['shield_distance_m']*self.shield_unit_points
