"""Nine-row stacked infographic layout, safe zone x<=890 below y920."""
ROWS=('Sun','Mercury','Venus','Earth','Mars','Jupiter','Saturn','Uranus','Neptune')
def row_boxes(width=1080,height=1920):
    return [{'name':n,'box':(64,250+i*139,890,250+(i+1)*139)} for i,n in enumerate(ROWS)]
